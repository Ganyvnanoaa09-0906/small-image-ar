# -*- coding: utf-8 -*-
"""_eval_coarse.py — 评估粗层 AR（T=64）：top-1 + 生成布局可视化。

用法：python _eval_coarse.py --ckpt ./out/_coarse_ar\\ckpt_last.pt
输出：./out/_coarse_eval.png（上行=模型生成的 8×8 布局，下行=真实 8×8 布局）
"""

import os as _os, sys as _sys  # 让模式与工具脚本找到 model/
_here = _os.path.dirname(_os.path.abspath(__file__))
_sys.path.insert(0, _os.path.join(_here, "..", "model"))
ROOT = _os.path.dirname(_here)


def _p(env, *parts):
    """环境变量优先；否则落在仓库内的默认位置。"""
    return _os.environ.get(env, _os.path.join(ROOT, *parts))

import argparse
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "model"))
import loop_transformer as LT  # noqa: E402
import small_image_model_v2 as M  # noqa: E402
from small_vqvae import vqvae_from_ckpt  # noqa: E402

VQ = _p("AR_VQ", "weights", "vqvae_k256.pt")
COARSE_TOK = _p("AR_TOKENS_COARSE", "data", "tokens_8x8_coarse_k256.pt")
LOG = _os.path.join(_p("AR_OUT", "out"), "coarse_eval.log")


def log(m):
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(str(m) + "\n")
    print(m, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--out", default=_os.path.join(_p("AR_OUT", "out"), "coarse_eval.png"))
    a = ap.parse_args()
    pass  # 日志改为追加模式，避免截断看门狗的记录
    torch.set_num_threads(4)

    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    cd = dict(ck["cfg"])
    fset = set(M.SmallImageConfigV2.__dataclass_fields__.keys())
    cfg = M.SmallImageConfigV2(**{k: v for k, v in cd.items() if k in fset})
    m = M.SmallARImageModelV2(cfg)
    m.load_state_dict(ck["model"], strict=False)
    m.eval()
    log("[coarse] ckpt=%s ｜ grid=%d ｜ T=%d ｜ vocab=%d" % (
        a.ckpt, cfg.grid, cfg.total_tokens, cfg.vocab_size))

    tok = torch.load(COARSE_TOK, map_location="cpu", weights_only=False).long()
    val = tok[-256:]
    V = cfg.vocab_size
    with torch.no_grad():
        s, hits, tot = 0.0, 0, 0
        for i in range(0, val.shape[0], 16):
            b = val[i:i + 16]
            lg = m.forward_logits(b)[1][0]
            s += float(F.cross_entropy(lg[:, :-1].reshape(-1, V), b[:, 1:].reshape(-1))) * b.shape[0]
            pred = lg[:, :-1].argmax(-1)
            hits += int((pred == b[:, 1:]).sum())
            tot += pred.numel()
    ce = s / val.shape[0]
    log("[coarse] CE %.4f ｜ bits/token %.3f ｜ top-1 %.1f%%" % (
        ce, ce / np.log(2), 100.0 * hits / max(1, tot)))

    p0 = torch.bincount(tok[:-500].reshape(-1), minlength=V).float()
    p0 = p0 / p0.sum()
    torch.manual_seed(0)
    with torch.no_grad():
        gen = m.generate(steps=64, batch=a.n, top_k=None, temperature=0.85,
                         rep_penalty=1.0, rep_window=0, seed_probs=p0)
    gen = gen[0] if isinstance(gen, (tuple, list)) else gen

    vq = vqvae_from_ckpt(VQ)
    if isinstance(vq, (tuple, list)):
        vq = vq[0]
    vq.eval()
    cb = vq.vq.codebook.weight

    def dec8(codes):
        z = cb[codes.reshape(-1)].view(1, 8, 8, -1).permute(0, 3, 1, 2).contiguous()
        with torch.no_grad():
            im = (vq.dec(z).clamp(-1, 1) * 0.5 + 0.5)[0]
        return F.interpolate(im.unsqueeze(0), size=(256, 256), mode="bicubic")[0]

    from PIL import Image, ImageDraw
    S = 256
    sheet = Image.new("RGB", (S * a.n, (S + 18) * 2), (255, 255, 255))
    dr = ImageDraw.Draw(sheet)
    for r, (name, codes) in enumerate((
            ("generated (T=0.85)", gen),
            ("real coarse", tok[-a.n:]))):
        y = r * (S + 18)
        dr.text((4, y + 3), name, fill=(0, 0, 0))
        for c in range(a.n):
            sheet.paste(Image.fromarray((dec8(codes[c]).permute(1, 2, 0).numpy() * 255).astype(np.uint8)),
                        (c * S, y + 18))
    sheet.save(a.out)
    log("[coarse] 出图 %s（上行=生成布局，下行=真实布局）" % a.out)


if __name__ == "__main__":
    main()
