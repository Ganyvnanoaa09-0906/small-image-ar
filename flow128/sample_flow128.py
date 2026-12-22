# -*- coding: utf-8 -*-
"""flow128/sample_flow128.py — 用 flow128 的 ckpt 采样（rectified flow，Euler 积分，128×128）。

权重在 GitHub Release v0.4-flow128 的 asset：small-image-flow128_v0.4_step20000.pt
用法：
  python flow128/sample_flow128.py --ckpt weights/small-image-flow128_v0.4_step20000.pt \
      --out out/flow128_samples.png --n 64 --steps 32 --seed 12345
CPU 也能跑（慢）；有 GPU 自动用 GPU。
"""
import argparse
import math
import os
import sys

import numpy as np
import torch
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from train_flow128 import UNet  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", default="out/flow128_samples.png")
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--steps", type=int, default=32)
    ap.add_argument("--seed", type=int, default=12345)
    ap.add_argument("--cols", type=int, default=8)
    ap.add_argument("--which", default="ema", choices=["ema", "model"])
    ap.add_argument("--cpu", action="store_true")
    a = ap.parse_args()
    dev = "cpu" if a.cpu or not torch.cuda.is_available() else "cuda"
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    net = UNet(128).to(dev)
    net.load_state_dict(ck[a.which])
    net.eval()
    g = torch.Generator(device=dev).manual_seed(a.seed)
    x = torch.randn(a.n, 3, 128, 128, device=dev, generator=g)
    with torch.no_grad():
        for i in range(a.steps):
            t = torch.full((a.n,), (i + 0.5) / a.steps, device=dev)
            x = x + (1.0 / a.steps) * net(x, t)
    arr = ((x.clamp(-1, 1) * 0.5 + 0.5).permute(0, 2, 3, 1).cpu().numpy() * 255).astype(np.uint8)
    cols = a.cols
    S = 128
    rows = int(math.ceil(a.n / cols))
    grid = Image.new("RGB", (cols * S, rows * S))
    for i in range(a.n):
        r, c = divmod(i, cols)
        grid.paste(Image.fromarray(arr[i]), (c * S, r * S))
    od = os.path.dirname(os.path.abspath(a.out))
    if od:
        os.makedirs(od, exist_ok=True)
    grid.save(a.out)
    npy = os.path.splitext(a.out)[0] + ".npy"
    np.save(npy, arr)
    print("[flow128] %s -> %s (%dx%d), npy %s" % (os.path.basename(a.ckpt), a.out, grid.size[0], grid.size[1], npy))


if __name__ == "__main__":
    main()
