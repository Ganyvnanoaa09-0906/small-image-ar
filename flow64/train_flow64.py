# -*- coding: utf-8 -*-
"""_flow64_pilot.py — 方案2 新路线：像素空间 Flow Matching（rectified flow）64×64 小 UNet 探路。
x_t = (1-t)*x0 + t*x1, x0~N(0,1), x1=real; 模型预测速度 v=x1-x0；采样 Euler 从噪声积分到数据。
用法：python _flow64_pilot.py --data gan_data_64.npy --steps 20000 --bs 64 --out runs/flow64
"""
import argparse
import math
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image


def temb_sin(t, dim=128):
    half = dim // 2
    freqs = torch.exp(torch.arange(half, device=t.device, dtype=torch.float32) * (-math.log(1000.0) / (half - 1)))
    a = t[:, None] * freqs[None, :] * 1000.0
    return torch.cat([a.sin(), a.cos()], dim=-1)


class ResBlock(nn.Module):
    def __init__(self, cin, cout, td=256):
        super().__init__()
        self.n1 = nn.GroupNorm(8, cin); self.c1 = nn.Conv2d(cin, cout, 3, padding=1)
        self.tp = nn.Linear(td, cout)
        self.n2 = nn.GroupNorm(8, cout); self.c2 = nn.Conv2d(cout, cout, 3, padding=1)
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x, te):
        h = self.c1(F.silu(self.n1(x)))
        h = h + self.tp(F.silu(te))[:, :, None, None]
        h = self.c2(F.silu(self.n2(h)))
        return h + self.skip(x)


class UNet(nn.Module):
    def __init__(self, c0=64, td=256):
        super().__init__()
        c = [c0, c0 * 2, c0 * 3, c0 * 4]
        self.tmlp = nn.Sequential(nn.Linear(128, td), nn.SiLU(), nn.Linear(td, td))
        self.td = td
        self.in_conv = nn.Conv2d(3, c[0], 3, padding=1)
        self.d1 = ResBlock(c[0], c[0], td)                      # 64
        self.ds1 = nn.Conv2d(c[0], c[1], 3, stride=2, padding=1)  # 32
        self.d2 = ResBlock(c[1], c[1], td)
        self.ds2 = nn.Conv2d(c[1], c[2], 3, stride=2, padding=1)  # 16
        self.d3 = ResBlock(c[2], c[2], td)
        self.ds3 = nn.Conv2d(c[2], c[3], 3, stride=2, padding=1)  # 8
        self.m1 = ResBlock(c[3], c[3], td)
        self.m2 = ResBlock(c[3], c[3], td)
        self.us3 = nn.ConvTranspose2d(c[3], c[2], 2, stride=2)
        self.u3 = ResBlock(c[2] * 2, c[2], td)
        self.us2 = nn.ConvTranspose2d(c[2], c[1], 2, stride=2)
        self.u2 = ResBlock(c[1] * 2, c[1], td)
        self.us1 = nn.ConvTranspose2d(c[1], c[0], 2, stride=2)
        self.u1 = ResBlock(c[0] * 2, c[0], td)
        self.outn = nn.GroupNorm(8, c[0])
        self.outc = nn.Conv2d(c[0], 3, 3, padding=1)

    def forward(self, x, t):
        te = self.tmlp(temb_sin(t, 128))
        h0 = self.in_conv(x)
        h1 = self.d1(h0, te)
        h2 = self.d2(self.ds1(h1), te)
        h3 = self.d3(self.ds2(h2), te)
        m = self.ds3(h3)
        m = self.m2(self.m1(m, te), te)
        u = self.u3(torch.cat([self.us3(m), h3], 1), te)
        u = self.u2(torch.cat([self.us2(u), h2], 1), te)
        u = self.u1(torch.cat([self.us1(u), h1], 1), te)
        return self.outc(F.silu(self.outn(u)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--size", type=int, default=64)
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--out", default="runs/flow64")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--log-every", type=int, default=200)
    ap.add_argument("--sample-every", type=int, default=2000)
    ap.add_argument("--ckpt-every", type=int, default=5000)
    ap.add_argument("--ema", type=float, default=0.999)
    ap.add_argument("--n-sample", type=int, default=64)
    ap.add_argument("--sample-steps", type=int, default=32)
    ap.add_argument("--cpu-smoke", action="store_true")
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    dev = "cpu" if a.cpu_smoke or not torch.cuda.is_available() else "cuda"
    os.makedirs(a.out, exist_ok=True)
    data = np.load(a.data, mmap_mode="r")
    N = data.shape[0]
    print("[flow] data %s shape=%s dev=%s" % (a.data, data.shape, dev), flush=True)
    model = UNet().to(dev)
    nparam = sum(p.numel() for p in model.parameters())
    print("[flow] UNet params %.2fM" % (nparam / 1e6), flush=True)
    ema = UNet().to(dev)
    ema.load_state_dict(model.state_dict())
    for p in ema.parameters():
        p.requires_grad_(False)
    opt = torch.optim.Adam(model.parameters(), lr=a.lr, betas=(0.9, 0.99))

    def lr_at(step):
        warm = 200
        if step < warm:
            return a.lr * (step + 1) / warm
        prog = (step - warm) / max(1, a.steps - warm)
        return 1e-5 + (a.lr - 1e-5) * 0.5 * (1 + math.cos(math.pi * prog))

    def save_samples(tag):
        with torch.no_grad():
            z = torch.randn(a.n_sample, 3, a.size, a.size, device=dev)
            x = z
            ns = a.sample_steps
            dt = 1.0 / ns
            for i in range(ns):
                t = torch.full((a.n_sample,), (i + 0.5) / ns, device=dev)
                v = ema(x, t)
                x = x + dt * v
        arr = ((x.clamp(-1, 1) * 0.5 + 0.5).permute(0, 2, 3, 1).cpu().numpy() * 255).astype(np.uint8)
        np.save(os.path.join(a.out, "samples_%s.npy" % tag), arr)
        cols = 8; S = a.size
        grid = Image.new("RGB", (cols * S, cols * S))
        for i in range(a.n_sample):
            r, c = divmod(i, cols)
            grid.paste(Image.fromarray(arr[i]), (c * S, r * S))
        grid.save(os.path.join(a.out, "samples_%s.png" % tag))

    t0 = time.time()
    model.train()
    for step in range(1, a.steps + 1):
        idx = np.random.randint(0, N, size=a.bs)
        x1 = torch.from_numpy(np.asarray(data[idx])).to(dev).permute(0, 3, 1, 2).float() / 127.5 - 1.0
        x0 = torch.randn_like(x1)
        t = torch.rand(a.bs, device=dev)
        tt = t[:, None, None, None]
        xt = (1 - tt) * x0 + tt * x1
        target = x1 - x0
        pred = model(xt, t)
        loss = F.mse_loss(pred, target)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
        for g in opt.param_groups:
            g["lr"] = lr_at(step - 1)
        opt.step()
        with torch.no_grad():
            for pe, p in zip(ema.parameters(), model.parameters()):
                pe.mul_(a.ema).add_(p, alpha=1 - a.ema)
        if step % a.log_every == 0 or step == 1:
            print("[flow] step %d  mse %.4f  lr %.2e  gnorm %.2f  %.1fs" % (step, float(loss), lr_at(step - 1), gn, time.time() - t0), flush=True)
        if step % a.sample_every == 0 or step == a.steps:
            model.eval(); save_samples("%06d" % step); model.train()
            print("[flow] samples saved @%d (%.1fs)" % (step, time.time() - t0), flush=True)
        if step % a.ckpt_every == 0 or step == a.steps:
            torch.save({"model": model.state_dict(), "ema": ema.state_dict(), "step": step, "args": vars(a)}, os.path.join(a.out, "ckpt_%06d.pt" % step))
    print("[flow] done %d steps %.1fs" % (a.steps, time.time() - t0), flush=True)


if __name__ == "__main__":
    main()
