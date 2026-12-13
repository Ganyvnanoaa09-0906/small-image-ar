# -*- coding: utf-8 -*-
"""_cross_eval.py — cross 注入版的评估：条件验证 + 端到端出图 + realness。

用法：
  python _cross_eval.py --ckpt ./out/_cross_ar\\ckpt_last.pt --n 8
输出：
  ./out/_cross_eval.png（四行：粗层生成 / 二级+真值粗 / 二级+自生成粗 / 真实 token）
  ./out/_cross_eval.json（三组条件 CE + 各行 realness）
  ./out/_cross_eval.log
"""

import os as _os, sys as _sys  # 让模式与工具脚本找到 model/
_here = _os.path.dirname(_os.path.abspath(__file__))
_sys.path.insert(0, _os.path.join(_here, "..", "model"))
ROOT = _os.path.dirname(_here)


def _p(env, *parts):
    """环境变量优先；否则落在仓库内的默认位置。"""
    return _os.environ.get(env, _os.path.join(ROOT, *parts))

import argparse
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "model"))
import loop_transformer as LT  # noqa: E402
import small_image_model_v2 as M  # noqa: E402
from small_vqvae import vqvae_from_ckpt  # noqa: E402

VQ = _p("AR_VQ", "weights", "vqvae_k256.pt")
COARSE = _p("AR_TOKENS_COARSE", "data", "tokens_8x8_coarse_k256.pt")
FINE = _p("AR_TOKENS", "data", "tokens_k256.pt")
LOG = _os.path.join(_p("AR_OUT", "out"), "cross_eval.log")


def log(m):
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(str(m) + "\n")
    print(m, flush=True)


def load(ckpt):
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    cd = dict(ck["cfg"])
    fset = set(M.SmallImageConfigV2.__dataclass_fields__.keys())
    cfg = M.SmallImageConfigV2(**{k: v for k, v in cd.items() if k in fset})
    m = M.SmallARImageModelV2(cfg)
    lc = ck.get("loop_cfg") or {}
    try:
        ll = int(lc.get("loop_L", 2) or 2)
        m.set_loop(LT.LoopConfig(loop_start=int(lc.get("loop_start", 4) or 4),
                                 loop_end=int(lc.get("loop_end", 7) or 7),
                                 loop_L=ll, loop_L_max=max(ll, 3)))
    except Exception:
        pass
    m.load_state_dict(ck["model"], strict=False)
    m.eval()
    return m, cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--out", default=_os.path.join(_p("AR_OUT", "out"), "cross_eval.png"))
    ap.add_argument("--coarse-model", default=_p("AR_CKPT_COARSE", "ckpt", "coarse_ckpt_last.pt"),
                    help="用于「自己生成粗 token」那一路的粗层模型")
    a = ap.parse_args()
    torch.set_num_threads(5)
    m, cfg = load(a.ckpt)
    V = cfg.vocab_size
    log("[cross] ckpt=%s ｜ cond_mode=%s ｜ T=%d ｜ vocab=%d" % (
        a.ckpt, getattr(cfg, "cond_mode", "?"), cfg.total_tokens, V))

    coarse = torch.load(COARSE, map_location="cpu", weights_only=False).long()
    fine = torch.load(FINE, map_location="cpu", weights_only=False).long()
    val = fine[-a.n:]
    cval = coarse[-a.n:]

    def oh(c):
        return F.one_hot(c.long(), V).float()

    # ---- ① 条件验证 ----
    with torch.no_grad():
        def ce_with(cond):
            lg = m.forward_logits(val, oh(cond))[1][0]
            return float(F.cross_entropy(lg[:, :-1].reshape(-1, V), val[:, 1:].reshape(-1)))
        ce_ok = ce_with(cval)
        ce_shuf = ce_with(cval[torch.randperm(a.n)])
        ce_zero = ce_with(torch.zeros_like(cval))
    log("[cross] 正确粗 token CE = %.4f" % ce_ok)
    log("[cross] 打乱粗 token CE = %.4f（Δ = %+.4f）" % (ce_shuf, ce_shuf - ce_ok))
    log("[cross] 全零粗 token CE = %.4f（Δ = %+.4f）" % (ce_zero, ce_zero - ce_ok))
    log("[cross] 判据（打乱后高 ≥0.02）⇒ %s" % (
        "条件生效 ✓" if (ce_shuf - ce_ok) > 0.02 else "条件可能被忽略 ✗"))

    # ---- ② 采样 ----
    p0 = torch.bincount(fine[:-500].reshape(-1), minlength=V).float()
    p0 = p0 / p0.sum()
    torch.manual_seed(0)
    with torch.no_grad():
        g_gt = m.generate(text_cond=oh(cval), steps=cfg.total_tokens, top_k=8, temperature=0.30,
                          rep_penalty=1.0, rep_window=0, seed_probs=p0)
    g_gt = g_gt[0] if isinstance(g_gt, (tuple, list)) else g_gt

    # 用粗层模型自己生成粗 token
    cg = None
    if os.path.exists(a.coarse_model):
        cm, ccfg = load(a.coarse_model)
        p0c = torch.bincount(coarse[:-500].reshape(-1), minlength=V).float()
        p0c = p0c / p0c.sum()
        torch.manual_seed(0)
        with torch.no_grad():
            cg = cm.generate(steps=64, batch=a.n, top_k=None, temperature=0.85,
                             rep_penalty=1.0, rep_window=0, seed_probs=p0c)
        cg = cg[0] if isinstance(cg, (tuple, list)) else cg
        torch.manual_seed(0)
        with torch.no_grad():
            g_gen = m.generate(text_cond=oh(cg), steps=cfg.total_tokens, top_k=8, temperature=0.30,
                               rep_penalty=1.0, rep_window=0, seed_probs=p0)
        g_gen = g_gen[0] if isinstance(g_gen, (tuple, list)) else g_gen

    # ---- ③ 解码 + realness ----
    vq, _ = vqvae_from_ckpt(VQ)
    vq.eval()
    cb = vq.vq.codebook.weight
    g = int(cfg.grid)

    def dec(codes):
        z = cb[codes.reshape(-1)].view(1, g, g, -1).permute(0, 3, 1, 2).contiguous()
        with torch.no_grad():
            return (vq.dec(z).clamp(-1, 1) * 0.5 + 0.5)[0]

    def dec_coarse(codes):
        z = cb[codes.reshape(-1)].view(1, 8, 8, -1).permute(0, 3, 1, 2).contiguous()
        with torch.no_grad():
            im = (vq.dec(z).clamp(-1, 1) * 0.5 + 0.5)[0]
        return F.interpolate(im.unsqueeze(0), size=(256, 256), mode="bicubic")[0]

    rows = [("coarse (own model)", [dec_coarse(cval[i] if cg is None else cg[i]) for i in range(a.n)]),
            ("cross + GT coarse", [dec(g_gt[i]) for i in range(a.n)]),
            ("real tokens", [dec(val[i]) for i in range(a.n)])]
    if cg is not None:
        rows.insert(2, ("cross + own coarse", [dec(g_gen[i]) for i in range(a.n)]))

    from torchvision import models
    st = np.load(_p("AR_REALSTATS", "data", "realstats.npz"))
    MU = torch.tensor(st["mean"], dtype=torch.float32)
    rnet = models.resnet18(weights=None)
    rnet.load_state_dict(torch.load(os.path.join(os.environ.get("TORCH_HOME", _p("AR_TORCH_HOME", "data", "_torchhome")),
                                                 "hub", "checkpoints", "resnet18-f37072fd.pth"),
                                    map_location="cpu", weights_only=True))
    rnet.fc = torch.nn.Identity(); rnet.eval()
    MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    metrics = {"ce_ok": ce_ok, "ce_shuf": ce_shuf, "ce_zero": ce_zero}
    for name, imgs in rows:
        x = F.interpolate(torch.stack(imgs), size=(224, 224), mode="bilinear", align_corners=False)
        with torch.no_grad():
            feat = rnet((x - MEAN) / STD)
            feat = feat / feat.norm(dim=1, keepdim=True)
            d = (feat - MU).norm(dim=1).numpy()
        metrics[name] = {"median": float(np.median(d)), "min": float(d.min())}
        log("[cross] %-22s realness 中位 %.3f（最好 %.3f）" % (name, np.median(d), d.min()))

    from PIL import Image, ImageDraw
    S = 256
    sheet = Image.new("RGB", (S * a.n, (S + 18) * len(rows)), (255, 255, 255))
    dr = ImageDraw.Draw(sheet)
    for r, (name, imgs) in enumerate(rows):
        y = r * (S + 18)
        dr.text((4, y + 3), name, fill=(0, 0, 0))
        for c, im in enumerate(imgs):
            sheet.paste(Image.fromarray((im.permute(1, 2, 0).numpy() * 255).astype(np.uint8)),
                        (c * S, y + 18))
    sheet.save(a.out)
    json.dump(metrics, open(os.path.splitext(a.out)[0] + ".json", "w"), indent=1)
    log("[cross] 出图 %s" % a.out)


if __name__ == "__main__":
    main()
