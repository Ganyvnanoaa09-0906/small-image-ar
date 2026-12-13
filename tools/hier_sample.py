# -*- coding: utf-8 -*-
"""_hier_sample.py — 分层生成：粗层出布局 → 第二级条件补细节 → 解码出图。

用法（两级 ckpt 备好后）：
  python _hier_sample.py --coarse ./out/_coarse_ar\\ckpt_last.pt \
      --stage2 ./out/_cond_ar\\ckpt_last.pt --n 4 --out ./out/_hier_samples.png

输出图四行：
  ① 粗层 token 的解码（64×64 缩略，看布局）
  ② 第二级条件生成（粗=真值时的上限对照，若 --gt-coarse）
  ③ 第二级条件生成（粗=模型自己生成）
  ④ 真实 token 解码（参考）
"""

import os as _os, sys as _sys  # 让模式与工具脚本找到 model/
_here = _os.path.dirname(_os.path.abspath(__file__))
_sys.path.insert(0, _os.path.join(_here, "..", "model"))
ROOT = _os.path.dirname(_here)


def _p(env, *parts):
    """环境变量优先；否则落在仓库内的默认位置。"""
    return _os.environ.get(env, _os.path.join(ROOT, *parts))

import argparse
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

LIB = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "model")
sys.path.insert(0, LIB)
import loop_transformer as LT  # noqa: E402
import small_image_model_v2 as M  # noqa: E402
from small_vqvae import vqvae_from_ckpt  # noqa: E402

VQ = _p("AR_VQ", "weights", "vqvae_k256.pt")
COARSE_TOK = _p("AR_TOKENS_COARSE", "data", "tokens_8x8_coarse_k256.pt")
FINE_TOK = _p("AR_TOKENS", "data", "tokens_k256.pt")
LOG = _os.path.join(_p("AR_OUT", "out"), "hier_sample.log")


def log(m):
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(str(m) + "\n")
    print(m, flush=True)


def load(path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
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


def build_order(grid, cond_len):
    side = int(round(cond_len ** 0.5))
    step = max(1, grid // side)
    coarse = [(i * step) * grid + (j * step) for i in range(side) for j in range(side)]
    return torch.tensor(coarse + list(range(grid * grid)), dtype=torch.long)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--coarse", required=True)
    ap.add_argument("--stage2", required=True)
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--out", default=_os.path.join(_p("AR_OUT", "out"), "hier_samples.png"))
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    open(LOG, "w", encoding="utf-8").close()
    torch.set_num_threads(4)

    cm, ccfg = load(a.coarse)          # grid=8, T=64
    sm, scfg = load(a.stage2)          # grid=32, T=1088, 前 64 为条件
    K = 64
    assert scfg.total_tokens == K + scfg.grid ** 2, (scfg.total_tokens, scfg.grid)
    sm.order = build_order(scfg.grid, K)

    vq = vqvae_from_ckpt(VQ)
    if isinstance(vq, (tuple, list)):
        vq = vq[0]
    vq.eval()
    cb = vq.vq.codebook.weight

    coarse_real = torch.load(COARSE_TOK, map_location="cpu", weights_only=False).long()
    fine_real = torch.load(FINE_TOK, map_location="cpu", weights_only=False).long()

    def dec_fine(codes):
        z = cb[codes.reshape(-1)].view(1, 32, 32, -1).permute(0, 3, 1, 2).contiguous()
        with torch.no_grad():
            return (vq.dec(z).clamp(-1, 1) * 0.5 + 0.5)[0]

    def dec_coarse(codes):
        z = cb[codes.reshape(-1)].view(1, 8, 8, -1).permute(0, 3, 1, 2).contiguous()
        with torch.no_grad():
            im = (vq.dec(z).clamp(-1, 1) * 0.5 + 0.5)[0]
        return F.interpolate(im.unsqueeze(0), size=(256, 256), mode="nearest")[0]

    torch.manual_seed(a.seed)
    # ① 粗层生成（T=64）
    p0c = torch.bincount(coarse_real[:-500].reshape(-1), minlength=256).float()
    p0c = p0c / p0c.sum()
    with torch.no_grad():
        cg = cm.generate(steps=64, batch=a.n, top_k=None, temperature=0.85,
                         rep_penalty=1.0, rep_window=0, seed_probs=p0c)
    cg = cg[0] if isinstance(cg, (tuple, list)) else cg
    log("[hier] 粗层生成 %s" % (tuple(cg.shape),))

    # ② 用【真值粗 token】条件生成（上限对照）
    p0f = torch.bincount(fine_real[:-500].reshape(-1), minlength=256).float()
    p0f = p0f / p0f.sum()
    gt_coarse = coarse_real[-a.n:]
    with torch.no_grad():
        cf_gt = sm.generate(steps=K + 1024, batch=a.n, top_k=8, temperature=0.30,
                            rep_penalty=1.0, rep_window=0, seed_probs=p0f,
                            prefix=gt_coarse)
    cf_gt = cf_gt[0] if isinstance(cf_gt, (tuple, list)) else cf_gt

    # ③ 用【自己生成的粗 token】条件生成
    with torch.no_grad():
        cf_gen = sm.generate(steps=K + 1024, batch=a.n, top_k=8, temperature=0.30,
                             rep_penalty=1.0, rep_window=0, seed_probs=p0f,
                             prefix=cg)
    cf_gen = cf_gen[0] if isinstance(cf_gen, (tuple, list)) else cf_gen

    rows = [
        ("coarse generated (64x64)", [dec_coarse(cg[i]) for i in range(a.n)]),
        ("stage2 + GT coarse", [dec_fine(cf_gt[i, K:]) for i in range(a.n)]),
        ("stage2 + own coarse", [dec_fine(cf_gen[i, K:]) for i in range(a.n)]),
        ("real tokens", [dec_fine(fine_real[-a.n + i]) for i in range(a.n)]),
    ]

    # ---- realness 指标（越接近真实流形越好；真实图基线 0.5876，好图阈值 0.68）----
    import json
    import numpy as np
    from torchvision import models
    st = np.load(_p("AR_REALSTATS", "data", "realstats.npz"))
    MU = torch.tensor(st["mean"], dtype=torch.float32)
    rnet = models.resnet18(weights=None)
    rnet.load_state_dict(torch.load(os.path.join(os.environ.get("TORCH_HOME", _p("AR_TORCH_HOME", "data", "_torchhome")),
                                                 "hub", "checkpoints", "resnet18-f37072fd.pth"),
                                    map_location="cpu", weights_only=True))
    rnet.fc = torch.nn.Identity()
    rnet.eval()
    MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    metrics = {}
    for name, imgs in rows:
        x = F.interpolate(torch.stack(imgs), size=(224, 224), mode="bilinear", align_corners=False)
        with torch.no_grad():
            feat = rnet((x - MEAN) / STD)
            feat = feat / feat.norm(dim=1, keepdim=True)
            d = (feat - MU).norm(dim=1).numpy()
        metrics[name] = {"median": float(np.median(d)), "min": float(d.min())}
        log("[hier] %-26s realness 中位 %.3f（最好 %.3f）" % (name, np.median(d), d.min()))
    json.dump(metrics, open(os.path.splitext(a.out)[0] + ".json", "w"), indent=1)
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
    log("[hier] 出图 %s" % a.out)


if __name__ == "__main__":
    main()
