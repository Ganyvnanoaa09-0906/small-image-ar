# -*- coding: utf-8 -*-
"""dist_pipeline_ar.py — 跨机【流水线并行】训练 AR 模型（R5 跑前半，i5 跑后半）。

与张量并行的区别：只在一个层边界交换【激活】(B,T,d)，不是每步 all-reduce 全部权重。
  B=32, T=64, d=256 ⇒ 每 micro-batch 1 MB (fp16→2 MB fp32)，双向共 ~2-4 MB/步。

流水线调度（1F1B 简化版）：
  线程A(server/后半)：recv 激活 → fwd+bwd → send 梯度
  线程B(client/前半)：fwd → send 激活；recv 梯度 → bwd
两个线程同时跑，stage0 发完 chunk0 后立刻算 chunk1，stage1 同时处理 chunk0 ⇒ 自然重叠。

用法：
  # i5（后半，server）
  python dist_pipeline_ar.py --role server --host 0.0.0.0 --port 9527 --split 3 --steps 100 --micro 4
  # R5（前半，client）
  python dist_pipeline_ar.py --role client --host 192.168.1.10 --port 9527 --split 3 --steps 100 --micro 4
"""
from __future__ import annotations

import os as _os, sys as _sys  # 让模式与工具脚本找到 model/
_here = _os.path.dirname(_os.path.abspath(__file__))
_sys.path.insert(0, _os.path.join(_here, "..", "model"))
ROOT = _os.path.dirname(_here)


def _p(env, *parts):
    """环境变量优先；否则落在仓库内的默认位置。"""
    return _os.environ.get(env, _os.path.join(ROOT, *parts))


import argparse
import os
import socket
import struct
import sys
import threading
import time

try:
    sys.stdout.reconfigure(encoding="utf-8")
except AttributeError:
    pass

_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
for _p in (_REPO, os.path.join(_REPO, "scripts", "lib")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np
import torch
import torch.nn.functional as F

from scripts.lib.dist_local_sgd import build_model
from scripts.lib.small_image_model_v2 import run_blocks

HDR = struct.Struct("<cQ")          # kind(1B) + nbytes(8B)


def _own_params(modules):
    """收集给定模块自身的参数（不重复）。"""
    seen, out = set(), []
    for m in modules:
        for p in m.parameters():
            if id(p) not in seen:
                seen.add(id(p))
                out.append(p)
    return out


def send_frame(sock, kind: bytes, arr: np.ndarray | None = None, meta: bytes = b""):
    if arr is None:
        payload = meta
    else:
        payload = arr.tobytes()
    sock.sendall(HDR.pack(kind, len(payload)) + payload)


def recv_frame(sock, dtype=np.float32):
    hdr = b""
    while len(hdr) < HDR.size:
        chunk = sock.recv(HDR.size - len(hdr))
        if not chunk:
            raise EOFError("peer closed")
        hdr += chunk
    kind, n = HDR.unpack(hdr)
    buf = b""
    while len(buf) < n:
        chunk = sock.recv(min(1 << 20, n - len(buf)))
        if not chunk:
            raise EOFError("peer closed mid-frame")
        buf += chunk
    return kind, np.frombuffer(buf, dtype=dtype).copy() if n else np.zeros(0, dtype=dtype)


def load_tokens(path, batch):
    obj = torch.load(path, map_location="cpu")
    if isinstance(obj, dict):
        for v in obj.values():
            if torch.is_tensor(v):
                obj = v
                break
    toks = obj if torch.is_tensor(obj) else torch.as_tensor(obj)
    toks = toks.reshape(toks.shape[0], -1).long()
    return toks, batch


def forward_stage(blocks, x, model, cfg):
    return run_blocks(blocks, x, model.loop_idx, cfg.loop_times, None, None, None, None,
                      loop_cfg=model.loop_cfg, loop_mods=model.loop_mods)


def dense_loss(model, h, tokens):
    """use_bos=True ⇒ logits[:, i] 预测 tokens[:, i]（不移位）。"""
    V = model.cfg.vocab_size
    lg = model.gen_head.logits(h)
    if isinstance(lg, (tuple, list)):
        lg = lg[0]          # (logits, aux) —— 与 val_ce 一致取第一个
    return F.cross_entropy(lg.reshape(-1, V), tokens.reshape(-1)), lg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--role", required=True, choices=["server", "client"])
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=9527)
    ap.add_argument("--split", type=int, default=3)
    ap.add_argument("--steps", type=int, default=60)
    ap.add_argument("--micro", type=int, default=4)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--data", default=_p("AR_TOKENS_8X8", "data", "tokens_8x8_pool.pt"))
    ap.add_argument("--n-layer", type=int, default=6)
    ap.add_argument("--d-model", type=int, default=256)
    ap.add_argument("--fp16-wire", action="store_true", help="传输用 fp16（默认 fp32）")
    ap.add_argument("--check", type=float, default=None, help="与单机 loss 对照（server 侧打印）")
    a = ap.parse_args()

    torch.set_num_threads(a.threads)
    model, cfg = build_model(d_model=a.d_model, n_layer=a.n_layer)
    model.train()
    d_model = cfg.d_model
    T = cfg.total_tokens

    toks, B = load_tokens(a.data, a.batch)
    need = a.steps * B
    if toks.shape[0] < need:
        reps = (need + toks.shape[0] - 1) // toks.shape[0]
        toks = toks.repeat(reps, 1)
    micro_bs = B // a.micro
    assert micro_bs * a.micro == B, "batch 必须能被 micro 整除"

    if a.role == "client":
        # 前半：embed + blocks[:split]
        # 前半参数 = 全模型参数 − 后半参数（embed 是方法，不能当模块遍历）
        _back_ids = {id(p) for p in _own_params(list(model.blocks[a.split:]) + [model.gen_head])}
        if hasattr(model, "think_head"):
            _back_ids |= {id(p) for p in _own_params([model.think_head])}
        params = [p for p in model.parameters() if id(p) not in _back_ids]
        blocks = model.blocks[:a.split]
        sock = socket.socket()
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        sock.settimeout(180)
        sock.connect((a.host, a.port))
        sock.settimeout(None)
        print("client(前半 %d 层) 已连接 %s:%d" % (a.split, a.host, a.port), flush=True)
    else:
        parts = list(model.blocks[a.split:]) + [model.gen_head]
        if hasattr(model, "think_head"):
            parts.append(model.think_head)
        params = _own_params(parts)
        blocks = model.blocks[a.split:]
        srv = socket.socket()
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind((a.host, a.port))
        srv.listen(1)
        srv.settimeout(120)
        print("server(后半 %d 层) 监听 %s:%d，等待连接…" % (cfg.n_layer - a.split, a.host, a.port), flush=True)
        try:
            sock, addr = srv.accept()
        except socket.timeout:
            raise SystemExit("server: 120 s 内没有 client 连接，退出")
        sock.settimeout(None)
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        print("server 已接受来自 %s" % (addr,), flush=True)

    opt = torch.optim.AdamW(params, lr=a.lr)
    wire = np.float16 if a.fp16_wire else np.float32

    t_start = time.perf_counter()
    losses = []
    lock = threading.Lock()
    errors = []

    if a.role == "client":
        def stage0():
            try:
                for step in range(a.steps):
                    toks_step = toks[step * B:(step + 1) * B]
                    xs = []
                    for m in range(a.micro):
                        tm = toks_step[m * micro_bs:(m + 1) * micro_bs]
                        x = model.embed_bos(tm)
                        x = forward_stage(blocks, x, model, cfg)
                        send_frame(sock, b"F", x.detach().numpy().astype(wire))
                        xs.append(x)
                    for m in range(a.micro):
                        kind, g = recv_frame(sock, dtype=wire)
                        assert kind == b"G", kind
                        gt = torch.from_numpy(g.astype(np.float32)).reshape(xs[m].shape)
                        xs[m].backward(gt)
                    opt.step()
                    opt.zero_grad(set_to_none=True)
            except Exception as e:
                errors.append("stage0: %s: %s" % (type(e).__name__, e))

        th0 = threading.Thread(target=stage0)
        th0.start()
        th0.join()
        send_frame(sock, b"D")
        try:
            kind, meta = recv_frame(sock)
            if len(meta):
                losses = list(np.frombuffer(meta.tobytes(), dtype=np.float32))
        except Exception:
            pass
    else:
        def stage1():
            try:
                for step in range(a.steps):
                    toks_step = toks[step * B:(step + 1) * B]
                    step_loss = 0.0
                    for m in range(a.micro):
                        kind, xbuf = recv_frame(sock, dtype=wire)
                        if kind == b"D":
                            return
                        x = torch.from_numpy(xbuf.astype(np.float32)).reshape(micro_bs, T, d_model)
                        x.requires_grad_(True)
                        h = forward_stage(blocks, x, model, cfg)
                        tm = toks_step[m * micro_bs:(m + 1) * micro_bs]
                        loss, _ = dense_loss(model, h, tm)
                        loss.backward()
                        g = x.grad.detach().numpy().astype(wire)
                        send_frame(sock, b"G", g)
                        step_loss += float(loss) / a.micro
                    opt.step()
                    opt.zero_grad(set_to_none=True)
                    losses.append(step_loss)
                    if step % 5 == 0 or step == a.steps - 1:
                        print("step %3d loss %.4f ｜ %.1f s 累计" % (step, step_loss, time.perf_counter() - t_start), flush=True)
            except Exception as e:
                errors.append("stage1: %s: %s" % (type(e).__name__, e))

        th1 = threading.Thread(target=stage1)
        th1.start()
        th1.join()
        try:
            kind, _ = recv_frame(sock)
        except Exception:
            pass
        try:
            arr = np.array(losses, dtype=np.float32)
            send_frame(sock, b"L", None, meta=arr.tobytes())
        except Exception:
            pass

    wall = time.perf_counter() - t_start
    print("\n=== %s 完成 ===" % a.role, flush=True)
    if errors:
        print("ERRORS:", errors, flush=True)
    if losses:
        print("前 3 步 loss: %s" % [round(x, 4) for x in losses[:3]], flush=True)
        print("后 3 步 loss: %s" % [round(x, 4) for x in losses[-3:]], flush=True)
    print("步数 %d ｜ micro %d ｜ 墙钟 %.2f s ｜ **%.3f 步/s** ｜ 同步开销占比见下"
          % (a.steps, a.micro, wall, a.steps / wall), flush=True)
    if a.role == "server":
        print("平均每步 %.0f ms（对照：单机 8×8 batch32 ≈ 876 ms/步）" % (wall / max(1, a.steps) * 1000), flush=True)
    try:
        sock.close()
    except Exception:
        pass


if __name__ == "__main__":
    main()
