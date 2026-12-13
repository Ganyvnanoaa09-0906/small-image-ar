# -*- coding: utf-8 -*-
"""dist_local_sgd.py — 跨机训练：Local SGD（本地多步 + 定期权重平均）。

为什么不是标准数据并行：每步 all-reduce 需要 4×参数量 字节。
  8.28M 参数模型 ⇒ 每步 33 MB；WiFi 实测 12~16 MB/s ⇒ 每步多 2~3 s，而本地一步只要 0.3 s ⇒ 完全不可行。
Local SGD：本地跑 K 步再同步一次 ⇒ 通信量 ÷K。
  K=50 ⇒ 每 50 步传 33 MB（约 2.5 s），本地 15 s ⇒ 开销 ~14% ⇒ 净加速 ~1.7x（2 机）。

本文件提供：
  · average_state_dicts()      权重平均（纯函数）
  · LocalSGDWorker             训练侧封装：每 K 步落盘一次状态 + val
命令行（由编排方调用）：
  python dist_local_sgd.py --role train --data <tokens.pt> --steps 200 --K 50 \
      --shard 0 --nshard 2 --out <run_dir>
  训练过程中每 K 步把 state 写到 <run_dir>\\round_<r>_shard<S>.pt，并等待 <run_dir>\\go_<r>.flag
"""
from __future__ import annotations

import os as _os, sys as _sys  # 让模式与工具脚本找到 model/
_here = _os.path.dirname(_os.path.abspath(__file__))
_sys.path.insert(0, _os.path.join(_here, "..", "model"))
ROOT = _os.path.dirname(_here)


def _p(env, *parts):
    """环境变量优先；否则落在仓库内的默认位置。"""
    return _os.environ.get(env, _os.path.join(ROOT, *parts))


import os as _os
import sys as _sys

_here = _os.path.dirname(_os.path.abspath(__file__))
_root = _here
while _root and not _os.path.isdir(_os.path.join(_root, "bitsandbytes")):
    _parent = _os.path.dirname(_root)
    if _parent == _root:
        break
    _root = _parent
for _p in (_root, _here):
    if _p and _p not in _sys.path:
        _sys.path.insert(0, _p)

import argparse
import glob
import time

import torch
import torch.nn.functional as F

try:
    _sys.stdout.reconfigure(encoding="utf-8")
except AttributeError:
    pass


def average_state_dicts(paths):
    """把多个 state_dict 文件做算术平均（float 张量），返回平均后的 dict。"""
    acc = None
    n = 0
    for p in paths:
        sd = torch.load(p, map_location="cpu")
        if acc is None:
            acc = {k: v.clone().float() for k, v in sd.items() if torch.is_tensor(v)}
        else:
            for k, v in sd.items():
                if k in acc and torch.is_tensor(v):
                    acc[k] += v.float()
        n += 1
    if acc is None or n == 0:
        raise RuntimeError("没有可平均的 state_dict")
    for k in acc:
        acc[k] /= n
    return acc


def wait_for(path, timeout=600.0, poll=0.2):
    t0 = time.time()
    while not _os.path.exists(path):
        if time.time() - t0 > timeout:
            raise TimeoutError("等不到 " + path)
        time.sleep(poll)


def build_model(d_model=256, n_layer=6, total_tokens=64, vocab=1024, grid=8, seed=0):
    from scripts.lib.small_image_model_v2 import SmallImageConfigV2, SmallARImageModelV2
    torch.manual_seed(seed)
    cfg = SmallImageConfigV2(vocab_size=vocab, d_model=d_model, n_layer=n_layer,
                             n_head=8, n_kv_head=4, ffn_dim=d_model * 4,
                             total_tokens=total_tokens, grid=grid, use_bos=True,
                             cond_mode="none", pos_mode="2d", token_order="raster",
                             head_mode="flat", n_cluster=32)
    return SmallARImageModelV2(cfg), cfg


def val_ce(model, cfg, toks, n=64):
    model.eval()
    with torch.no_grad():
        x = toks[-n:]
        o = model.forward_logits(x, None)
        lg = o[1] if isinstance(o, (tuple, list)) else o
        lg = lg[0] if isinstance(lg, tuple) else lg
        V = lg.shape[-1]
        if getattr(cfg, "use_bos", False):
            ce = F.cross_entropy(lg.reshape(-1, V), x.reshape(-1))
        else:
            ce = F.cross_entropy(lg[:, :-1].reshape(-1, V), x[:, 1:].reshape(-1))
    model.train()
    return float(ce)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--role", default="train")
    ap.add_argument("--data", required=True)
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--K", type=int, default=50, help="每 K 步同步一次")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshard", type=int, default=2)
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--threads", type=int, default=5)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    _os.makedirs(a.out, exist_ok=True)

    toks = torch.load(a.data, map_location="cpu")
    if toks.ndim != 2:
        toks = toks.reshape(toks.shape[0], -1)
    toks = toks.long()
    model, cfg = build_model(total_tokens=toks.shape[1])
    # 每个 worker 用自己的数据分片（按样本取模），模拟数据并行
    data = toks[a.shard::a.nshard]

    opt = torch.optim.AdamW(model.parameters(), lr=a.lr)
    rng = torch.Generator().manual_seed(1234 + a.shard)
    model.train()

    nrounds = (a.steps + a.K - 1) // a.K
    t_start = time.time()
    step = 0
    for r in range(nrounds):
        # 本地 K 步
        for _ in range(min(a.K, a.steps - step)):
            idx = torch.randint(0, data.shape[0], (a.batch,), generator=rng)
            x = data[idx]
            o = model.forward_logits(x, None)
            lg = o[1] if isinstance(o, (tuple, list)) else o
            lg = lg[0] if isinstance(lg, tuple) else lg
            V = lg.shape[-1]
            if getattr(cfg, "use_bos", False):
                loss = F.cross_entropy(lg.reshape(-1, V), x.reshape(-1))
            else:
                loss = F.cross_entropy(lg[:, :-1].reshape(-1, V), x[:, 1:].reshape(-1))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            step += 1
        # 落盘本轮权重，等编排方平均完写回
        sp = _os.path.join(a.out, "round_%03d_shard%d.pt" % (r, a.shard))
        torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, sp)
        back = _os.path.join(a.out, "avg_%03d.flag" % r)
        wait_for(back)
        avg = torch.load(_os.path.join(a.out, "avg_%03d.pt" % r), map_location="cpu")
        miss = model.load_state_dict(avg, strict=False)
        if r == 0 and (miss.missing_keys or miss.unexpected_keys):
            print("[shard %d] load: miss=%d unexpected=%d"
                  % (a.shard, len(miss.missing_keys), len(miss.unexpected_keys)), flush=True)
        _os.remove(back)

    dt = time.time() - t_start
    vc = val_ce(model, cfg, toks)
    print("[shard %d] steps=%d rounds=%d ｜ %.2f s ｜ %.3f 步/s ｜ val_ce=%.4f"
          % (a.shard, step, nrounds, dt, step / dt, vc), flush=True)


if __name__ == "__main__":
    main()
