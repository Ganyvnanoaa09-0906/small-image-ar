# -*- coding: utf-8 -*-
"""tools/sample_ar.py — 用发布的 v0.1 权重采样并解码成一张拼图。

权重在 GitHub Release v0.1 的 assets 里（见仓库根目录 MODEL_CARD.md）：
  small-image-ar_v0.1_d512x10_k1024.pt   AR 模型 (~116 MB)
  vqvae_V32_k1024.pt                      VQ-VAE 分词器 (~58 MB)

用法:
  python tools/sample_ar.py --ckpt weights/small-image-ar_v0.1_d512x10_k1024.pt \
      --vq weights/vqvae_V32_k1024.pt --out out/sample.png --n 16 --temp 0.95 --topk 100 --seed 11

CPU 也能跑（慢）；有 GPU 时自动用 GPU。输出为 n 张 256×256 的拼图（cols 列）。
"""
import argparse
import math
import os
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
from model import small_image_model_v2 as M  # noqa: E402
from model import loop_transformer as LT  # noqa: E402


def load_ar(path, dev):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cd = dict(ck["cfg"])
    fields = set(M.SmallImageConfigV2.__dataclass_fields__.keys())
    cfg = M.SmallImageConfigV2(**{k: v for k, v in cd.items() if k in fields})
    m = M.SmallARImageModelV2(cfg)
    lc = ck.get("loop_cfg") or {}
    if lc:
        import inspect
        ok = set(inspect.signature(LT.LoopConfig.__init__).parameters)
        m.set_loop(LT.LoopConfig(**{k: v for k, v in lc.items() if k in ok}))
    miss, unexp = m.load_state_dict(ck["model"], strict=False)
    m.eval()
    m.to(dev)
    return m, cfg, len(miss), len(unexp)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, help="AR 模型权重（release asset）")
    ap.add_argument("--vq", required=True, help="VQ-VAE 权重（release asset）")
    ap.add_argument("--out", default="out/sample_sheet.png")
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--temp", type=float, default=0.95)
    ap.add_argument("--topk", type=int, default=100)
    ap.add_argument("--greedy", action="store_true")
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--cols", type=int, default=4)
    ap.add_argument("--size", type=int, default=256)
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    m, cfg, miss, unexp = load_ar(a.ckpt, dev)
    print("[sample] loaded %s ｜ d=%d L=%d vocab=%d T=%d ｜ missing=%d unexpected=%d ｜ dev=%s" % (
        os.path.basename(a.ckpt), cfg.d_model, cfg.n_layer, cfg.vocab_size, cfg.total_tokens, miss, unexp, dev), flush=True)
    T = int(cfg.total_tokens)
    g = int(cfg.grid)
    t0 = time.time()
    with torch.no_grad():
        out = m.generate(None, steps=T, top_k=(1 if a.greedy else a.topk),
                         temperature=(1.0 if a.greedy else a.temp),
                         rep_penalty=0.0, rep_window=1, batch=a.n, seed=a.seed)
    if isinstance(out, (tuple, list)):
        out = out[0]
    codes = out.reshape(a.n, g, g).cpu().long()
    print("[sample] generated %d images in %.1fs" % (a.n, time.time() - t0), flush=True)

    from model.small_vqvae import vqvae_from_ckpt
    vq = vqvae_from_ckpt(a.vq)
    if isinstance(vq, (tuple, list)):
        vq = vq[0]
    vq.eval()
    from PIL import Image, ImageDraw
    imgs = []
    with torch.no_grad():
        for i in range(a.n):
            emb = vq.vq.codebook(codes[i:i + 1])
            z = emb.permute(0, 3, 1, 2).contiguous()
            im = vq.dec(z).clamp(-1, 1) * 0.5 + 0.5
            arr = (im[0].permute(1, 2, 0).cpu().numpy() * 255).astype("uint8")
            imgs.append(Image.fromarray(arr).resize((a.size, a.size), Image.BICUBIC))
    cols = a.cols
    rows = int(math.ceil(a.n / cols))
    W, H = a.size * cols, (a.size + 16) * rows
    sheet = Image.new("RGB", (W, H), (255, 255, 255))
    dr = ImageDraw.Draw(sheet)
    for i, im in enumerate(imgs):
        r, c = divmod(i, cols)
        x, y = c * a.size, r * (a.size + 16)
        sheet.paste(im, (x, y + 16))
        dr.text((x + 3, y + 2), "#%d" % i, fill=(0, 0, 0))
    od = os.path.dirname(os.path.abspath(a.out))
    if od:
        os.makedirs(od, exist_ok=True)
    sheet.save(a.out)
    print("[sample] saved %s (%dx%d)" % (a.out, W, H), flush=True)


if __name__ == "__main__":
    main()
