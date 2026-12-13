# -*- coding: utf-8 -*-
"""_eval_full.py — 一个 ckpt 的完整评估（阶段指标 + 能力指标 + 出图）。

用法：
  python _eval_full.py --ckpt <ckpt> --vocab 256 --vq <vq ckpt> --tokens <token 文件> \
         --out ./out/_eval_x.png

输出：
  ① 阶段指标：CE / bits-per-token / teacher-forced top-1
  ② 贪婪解码 4 张（看是否还"整块纯色"= 只会猜均值）
  ③ 自由采样 4 张（T=0.85）
  ④ 前缀续画 4 张（前 3/4 真实 + 后 1/4 生成）
  ⑤ realness（对真实流形的距离）
  一张 4 行拼图 + 一份 json 指标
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
import time

import numpy as np
import torch
import torch.nn.functional as F

LIB = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "model")
sys.path.insert(0, LIB)
import loop_transformer as LT  # noqa: E402
import small_image_model_v2 as M  # noqa: E402
from small_vqvae import vqvae_from_ckpt  # noqa: E402


def log(m, fp=None):
    print(m, flush=True)
    if fp:
        fp.write(str(m) + "\n")
        fp.flush()


def load_model(ckpt):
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
                                 loop_L=ll, loop_L_max=max(ll, 3),
                                 loop_random=bool(lc.get("loop_random", False)),
                                 step_enc=bool(lc.get("step_enc", True)),
                                 cross_res=bool(lc.get("cross_res", True))))
    except Exception:
        pass
    m.load_state_dict(ck["model"], strict=False)
    m.eval()
    return m, cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--vq", required=True)
    ap.add_argument("--tokens", required=True)
    ap.add_argument("--out", default=_os.path.join(_p("AR_OUT", "out"), "eval_full.png"))
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    base = os.path.splitext(a.out)[0]
    fp = open(base + ".log", "w", encoding="utf-8")
    t0 = time.time()

    m, cfg = load_model(a.ckpt)
    V, T, g = cfg.vocab_size, cfg.total_tokens, cfg.grid
    tok = torch.load(a.tokens, map_location="cpu", weights_only=False).long()
    val = tok[-64:]
    log("[eval] ckpt=%s ｜ vocab=%d ｜ grid=%d ｜ T=%d" % (a.ckpt, V, g, T), fp)

    # ① 阶段指标
    with torch.no_grad():
        s, hits, tot = 0.0, 0, 0
        for i in range(0, val.shape[0], 8):
            b = val[i:i + 8]
            lg = m.forward_logits(b)[1][0]
            s += float(F.cross_entropy(lg[:, :-1].reshape(-1, V), b[:, 1:].reshape(-1))) * b.shape[0]
            pred = lg[:, :-1].argmax(-1)
            hits += int((pred == b[:, 1:]).sum())
            tot += pred.numel()
    ce = s / val.shape[0]
    bits = ce / np.log(2)
    top1 = 100.0 * hits / max(1, tot)
    log("[eval] CE %.4f ｜ bits/token %.3f ｜ top-1 %.1f%%" % (ce, bits, top1), fp)

    vq = vqvae_from_ckpt(a.vq)
    if isinstance(vq, (tuple, list)):
        vq = vq[0]
    vq.eval()
    st = np.load(_p("AR_REALSTATS", "data", "realstats.npz"))
    MU = torch.tensor(st["mean"], dtype=torch.float32)
    from torchvision import models
    rnet = models.resnet18(weights=None)
    rnet.load_state_dict(torch.load(os.path.join(os.environ.get("TORCH_HOME", _p("AR_TORCH_HOME", "data", "_torchhome")),
                                                 "hub", "checkpoints", "resnet18-f37072fd.pth"),
                                    map_location="cpu", weights_only=True))
    rnet.fc = torch.nn.Identity()
    rnet.eval()
    MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

    def decode(codes):
        z = vq.vq.codebook.weight[codes.reshape(-1)].view(1, g, g, -1).permute(0, 3, 1, 2).contiguous()
        with torch.no_grad():
            return (vq.dec(z).clamp(-1, 1) * 0.5 + 0.5)[0]

    def realness(imgs):
        x = F.interpolate(torch.stack(imgs), size=(224, 224), mode="bilinear", align_corners=False)
        with torch.no_grad():
            feat = rnet((x - MEAN) / STD)
            feat = feat / feat.norm(dim=1, keepdim=True)
            d = (feat - MU).norm(dim=1).numpy()
        return float(np.median(d)), float(d.min())

    p0 = torch.bincount(tok[:-500, 0].reshape(-1), minlength=V).float()
    p0 = p0 / p0.sum()
    rows, labels, metrics = [], [], {"ckpt": a.ckpt, "ce": ce, "bits": bits, "top1": top1}

    # ② 贪婪
    torch.manual_seed(0)
    with torch.no_grad():
        c = m.generate(steps=T, batch=4, top_k=None, temperature=0.01,
                       rep_penalty=1.0, rep_window=0, seed_probs=p0)
    c = c[0] if isinstance(c, (tuple, list)) else c
    imgs = [decode(c[i]) for i in range(4)]
    med, mn = realness(imgs)
    rows.append(imgs); labels.append("greedy T=0.01")
    metrics["greedy_realness_med"] = med
    log("[eval] 贪婪：realness 中位 %.3f" % med, fp)

    # ③ 自由采样
    torch.manual_seed(0)
    with torch.no_grad():
        c = m.generate(steps=T, batch=4, top_k=None, temperature=0.85,
                       rep_penalty=1.0, rep_window=0, seed_probs=p0)
    c = c[0] if isinstance(c, (tuple, list)) else c
    imgs = [decode(c[i]) for i in range(4)]
    med, mn = realness(imgs)
    rows.append(imgs); labels.append("sample T=0.85")
    metrics["sample_realness_med"] = med
    log("[eval] 采样：realness 中位 %.3f（最好 %.3f）" % (med, mn), fp)

    # ④ 前缀续画（前 3/4 真实）
    k = (T * 3) // 4
    torch.manual_seed(0)
    with torch.no_grad():
        c = m.generate(steps=T, batch=4, top_k=8, temperature=0.30,
                       rep_penalty=1.0, rep_window=0, seed_probs=p0,
                       prefix=tok[:4, :k])
    c = c[0] if isinstance(c, (tuple, list)) else c
    imgs = [decode(c[i]) for i in range(4)]
    med, mn = realness(imgs)
    rows.append(imgs); labels.append("prefix 768 + T=0.3")
    metrics["prefix_realness_med"] = med
    log("[eval] 前缀续画：realness 中位 %.3f（最好 %.3f）" % (med, mn), fp)

    # ⑤ 真实 token 重建（上限参考）
    imgs = [decode(tok[i]) for i in range(4)]
    rows.append(imgs); labels.append("real tokens (decode ceiling)")
    metrics["real_tokens_realness_med"] = realness(imgs)[0]

    from PIL import Image, ImageDraw
    S = 256
    sheet = Image.new("RGB", (S * 4, (S + 18) * len(rows)), (255, 255, 255))
    dr = ImageDraw.Draw(sheet)
    for r, imgs in enumerate(rows):
        y = r * (S + 18)
        dr.text((4, y + 3), labels[r], fill=(0, 0, 0))
        for cix, im in enumerate(imgs):
            sheet.paste(Image.fromarray((im.permute(1, 2, 0).numpy() * 255).astype(np.uint8)),
                        (cix * S, y + 18))
    sheet.save(a.out)
    json.dump(metrics, open(base + ".json", "w"), indent=1)
    log("[eval] 出图 %s ｜ 指标 %s.json ｜ 总耗时 %.1f 分钟" % (a.out, base, (time.time() - t0) / 60), fp)
    fp.close()


if __name__ == "__main__":
    main()
