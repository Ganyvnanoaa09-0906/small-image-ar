# -*- coding: utf-8 -*-
"""brain32_probe.py — 32×32 AR「大脑透视」探针（移植自 8×8 布局脑版 _brain_probe.py）。

对 d512×10 / T=1024 / vocab 1024 / causal（loop_start=4 loop_end=7 L=2）的 SmallARImageModelV2：
  ① hook SelfAttention.forward，采集每层（含 loop 第二遍）的平均注意力矩阵（64 张验证图 × 8 头）
  ② 它「看哪儿」：左邻 / 上行 / 左上 / 右上 / 同行前缀 / 上一行 / 更早行 / token0 的注意力质量
  ③ 它「多想得定」：teacher-forced 逐位置的熵(bit) / top-1 命中率 / CE
产出（--out-dir）：brain32_attn.png（LogNorm 热图）、brain32_conf.png（双轴曲线）、
                  brain32_probe.json、brain32_probe.log、brain32_A.pt（均值注意力，57MB）

用法（在仓库根目录）:
  python docs/brain32/brain32_probe.py \
      --ckpt ckpt/ft32_v4full_v100/ckpt_last.pt \
      --tokens data/tokens_32_v4full_k1024.pt \
      --out-dir out/brain32
依赖: torch, numpy, matplotlib（CPU 即可，约 2 分钟）
注意: 这张图就是本仓库当前最好 ckpt（val CE 4.18937，见 README）算出来的；输入 tokens 必须是 1024 词表(VQ k=1024)的 32×32 序列。
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "model"))
import small_image_model_v2 as M  # noqa: E402
import loop_transformer as LT  # noqa: E402

G = 32
T = G * G
CAP = []          # list of (block_idx, pass_idx, attn (B,nh,T,T) cpu float)
CNT = {}


def log(msg):
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(str(msg) + "\n")
    print(msg, flush=True)


def load_model():
    ck = torch.load(CKPT, map_location="cpu", weights_only=False)
    cd = dict(ck["cfg"])
    fields = set(M.SmallImageConfigV2.__dataclass_fields__.keys())
    cfg = M.SmallImageConfigV2(**{k: v for k, v in cd.items() if k in fields})
    m = M.SmallARImageModelV2(cfg)
    lc = ck.get("loop_cfg") or {}
    if lc:
        import inspect
        ok = set(inspect.signature(LT.LoopConfig.__init__).parameters)
        m.set_loop(LT.LoopConfig(**{k: v for k, v in lc.items() if k in ok}))
    m.load_state_dict(ck["model"])
    m.eval()
    return m, cfg


def patch_attention():
    """Monkeypatch SelfAttention.forward to record the softmax attention, math identical to the model's."""
    orig_fwd = M.SelfAttention.forward

    def patched(self, x, cache=None, append=True):
        B, TT, _ = x.shape
        q, k, v = self._qkv(x, B, TT)
        rep = self.nh // self.n_kv
        if rep > 1:
            k = k.repeat_interleave(rep, dim=1)
            v = v.repeat_interleave(rep, dim=1)
        s = torch.matmul(q, k.transpose(-2, -1)) * (self.hd ** -0.5)
        cm = torch.ones(TT, TT, dtype=torch.bool, device=s.device).triu(1)
        s = s.masked_fill(cm, float("-inf"))
        p = torch.softmax(s, dim=-1)
        tag = getattr(self, "_tag", -1)
        n = CNT.get(tag, 0)
        CNT[tag] = n + 1
        CAP.append((tag, n, p.detach().float().cpu()))
        y = torch.matmul(p, v)
        return self.o(y.transpose(1, 2).contiguous().view(B, TT, self.nh * self.hd))

    M.SelfAttention.forward = patched
    return orig_fwd


def main():
    global CKPT, TOK, LOG, OUT_ATTN, OUT_CONF, OUT_JSON
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=os.path.join(ROOT, "ckpt", "ft32_v4full_v100", "ckpt_last.pt"))
    ap.add_argument("--tokens", default=os.path.join(ROOT, "data", "tokens_32_v4full_k1024.pt"))
    ap.add_argument("--out-dir", default=os.path.join(ROOT, "out", "brain32"))
    ap.add_argument("--val-n", type=int, default=64)
    ap.add_argument("--bs", type=int, default=2)
    ap.add_argument("--threads", type=int, default=6)
    a = ap.parse_args()
    CKPT, TOK = a.ckpt, a.tokens
    os.makedirs(a.out_dir, exist_ok=True)
    LOG = os.path.join(a.out_dir, "brain32_probe.log")
    OUT_ATTN = os.path.join(a.out_dir, "brain32_attn.png")
    OUT_CONF = os.path.join(a.out_dir, "brain32_conf.png")
    OUT_JSON = os.path.join(a.out_dir, "brain32_probe.json")
    NVAL, BS = a.val_n, a.bs

    open(LOG, "w", encoding="utf-8").close()
    torch.set_num_threads(a.threads)
    torch.manual_seed(0)
    m, cfg = load_model()
    for i, blk in enumerate(m.blocks):
        blk.attn._tag = i
    log("[brain32] 模型 %s ｜ d=%d n_layer=%d n_head=%d n_kv=%d T=%d vocab=%d grid=%s mask_mode=%s" % (
        CKPT, cfg.d_model, cfg.n_layer, cfg.n_head, cfg.n_kv_head, cfg.total_tokens, cfg.vocab_size, cfg.grid, getattr(cfg, "mask_mode", "?")))
    _lc = torch.load(CKPT, map_location="cpu", weights_only=False).get("loop_cfg") or {}
    log("[brain32] loop_cfg: %s" % {k: _lc.get(k) for k in ("loop_start", "loop_end", "loop_L", "loop_L_max", "step_enc", "cross_res")})

    tok = torch.load(TOK, map_location="cpu", weights_only=False).long()
    va = tok[-NVAL:]
    u = torch.bincount(tok[:-128].reshape(-1), minlength=1024).float()
    pu = u / u.sum()
    uni_bits = float(-(pu * pu.clamp_min(1e-12).log()).sum() / math.log(2))
    log("[brain32] 验证序列 %s ｜ 最后一元熵 H=%.2f bit/token" % (tuple(va.shape), uni_bits))

    # ---- verify the patch reproduces the original logits ----
    with torch.no_grad():
        lg0 = m.forward_logits(va[:BS], None)[1][0]
    patch_attention()
    CAP.clear()
    CNT.clear()
    with torch.no_grad():
        lg1 = m.forward_logits(va[:BS], None)[1][0]
    d = float((lg0 - lg1).abs().max())
    log("[brain32] patch 前后 logits max|Δ| = %.3e（应 ~0）" % d)
    seq = [(t, n, tuple(p.shape)) for t, n, p in CAP]
    log("[brain32] 一次前向捕获 %d 个 attention ｜ 顺序: %s" % (len(CAP), [(t, n) for t, n, _ in seq]))
    CAP.clear()
    CNT.clear()

    # ---- accumulate attention mean & logits over the val images ----
    acc = {}
    bcnt = {}
    lg_list = []
    t0 = time.time()
    with torch.no_grad():
        for i in range(0, NVAL, BS):
            x = va[i:i + BS]
            lg = m.forward_logits(x, None)[1][0]
            lg_list.append(lg.cpu())
            for t, n, p in CAP:
                k = (t, n)
                s = p.sum(0)
                if k not in acc:
                    acc[k] = torch.zeros_like(s)
                    bcnt[k] = 0
                acc[k] += s
                bcnt[k] += x.shape[0]
            CAP.clear()
            CNT.clear()
            log("[brain32] batch %d/%d done (%.0fs)" % (i + BS, NVAL, time.time() - t0))
    lg = torch.cat(lg_list, 0)
    nh = cfg.n_head
    A = {k: acc[k].mean(0) / bcnt[k] for k in acc}    # mean over heads & batch -> (T,T)
    order = sorted(A.keys())
    torch.save(A, os.path.join(a.out_dir, "brain32_A.pt"))
    log("[brain32] 收集完成 %d 个 capture，%.0fs" % (len(order), time.time() - t0))

    # =========== ① attention statistics ===========
    idx = torch.arange(T)
    row = idx // G
    col = idx % G
    qmask = idx >= 1
    stats = {}
    for k in order:
        att = A[k]
        st = {}
        st["entropy_bits"] = float((-att[qmask].clamp_min(1e-12).log2() * att[qmask]).sum(-1).mean())
        st["top1_share"] = float(att[qmask].max(-1).values.mean())

        def mass2(mask):
            msk = mask & qmask[:, None]
            have = msk.sum(1) > 0
            if not have.any():
                return 0.0
            return float(((att * msk).sum(1) / msk.sum(1).clamp_min(1))[have].mean())

        st["left(i-1)"] = mass2((idx[None, :] == idx[:, None] - 1) & (col[:, None] > 0))
        st["up(i-32)"] = mass2((idx[None, :] == idx[:, None] - G) & (row[:, None] >= 1))
        st["upleft(i-33)"] = mass2((idx[None, :] == idx[:, None] - G - 1) & (row[:, None] >= 1) & (col[:, None] > 0))
        st["upright(i-31)"] = mass2((idx[None, :] == idx[:, None] - G + 1) & (row[:, None] >= 1) & (col[:, None] < G - 1))
        st["same_row_prefix"] = mass2((row[None, :] == row[:, None]) & (col[None, :] < col[:, None]))
        st["prev_row"] = mass2((row[None, :] == row[:, None] - 1))
        st["all_prev_rows"] = mass2((row[None, :] < row[:, None] - 1))
        st["token0"] = mass2((idx[None, :] == 0) & qmask[:, None])
        st["sum_class_mass"] = round(sum(st[x] for x in ("left(i-1)", "up(i-32)", "upleft(i-33)", "upright(i-31)", "same_row_prefix", "prev_row", "all_prev_rows", "token0")), 4)
        stats["%d,%d" % k] = st

    log("")
    log("[brain32] === 每层注意力统计（batch×heads 平均；T=1024, G=32）===")
    for k in order:
        st = stats["%d,%d" % k]
        log("  block %d pass %d ｜ 熵 %.2f bit ｜ top1 份额 %.3f ｜ 左邻 %.3f ｜ 上行 %.3f ｜ 左上 %.3f ｜ 右上 %.3f ｜ 同行前缀 %.3f ｜ 上一行 %.3f ｜ 更早行 %.3f ｜ token0 %.3f" % (
            k[0], k[1], st["entropy_bits"], st["top1_share"], st["left(i-1)"], st["up(i-32)"], st["upleft(i-33)"],
            st["upright(i-31)"], st["same_row_prefix"], st["prev_row"], st["all_prev_rows"], st["token0"]))

    a_last = A[order[-1]]
    for qi in (33, 64, 100, 543, 1023):
        v = a_last[qi]
        top = v.topk(5)
        log("[brain32] 末层 query %d (r%d,c%d) 关注: %s" % (
            qi, qi // G, qi % G, [("%d(r%d,c%d):%.3f" % (j, j // G, j % G, w)) for w, j in zip(top.values.tolist(), top.indices.tolist())]))

    # =========== ② per-position confidence (teacher forced) ===========
    lg_t = lg[:, :-1].float()
    tgt = va[:, 1:]
    ce_pos = F.cross_entropy(lg_t.reshape(-1, cfg.vocab_size), tgt.reshape(-1), reduction="none").reshape(NVAL, T - 1)
    p = F.softmax(lg_t, -1)
    ent_pos = (-(p * p.clamp_min(1e-12).log()).sum(-1)) / math.log(2)
    top1 = (lg_t.argmax(-1) == tgt).float()
    ent_m = ent_pos.mean(0)
    top1_m = top1.mean(0)
    ce_m = ce_pos.mean(0)
    log("")
    log("[brain32] === 逐位置：预测下一 token 的熵 / 命中 / CE ===")
    rows_sum = []
    for r in range(G - 1):
        s = slice(r * G, min(T - 1, (r + 1) * G))
        rec = {"row": r, "ent": float(ent_pos[:, s].mean()), "top1": float(top1[:, s].mean()), "ce": float(ce_pos[:, s].mean())}
        rows_sum.append(rec)
        log("  行 %d（pos %d..%d）｜ 熵 %.2f bit ｜ top1 %.1f%% ｜ CE %.3f nats" % (r, r * G, r * G + (s.stop - s.start) - 1, rec["ent"], 100 * rec["top1"], rec["ce"]))
    log("  总平均 ｜ 熵 %.2f bit ｜ top1 %.1f%% ｜ CE %.3f nats" % (float(ent_pos.mean()), 100 * float(top1.mean()), float(ce_pos.mean())))

    # =========== ③ plots ===========
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm

    n = len(order)
    cols = 4
    rows = int(math.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4.6 * cols, 4.3 * rows))
    axes = np.array(axes).reshape(-1)
    for ax, k in zip(axes, order):
        att = A[k].numpy().clip(1e-6, None)
        im = ax.imshow(att, cmap="magma", norm=LogNorm(vmin=1e-6, vmax=float(att.max())), interpolation="nearest")
        ax.set_title("block %d pass %d  H=%.2f bit" % (k[0], k[1], stats["%d,%d" % k]["entropy_bits"]), fontsize=11)
        ax.set_xlabel("key index (row-major, 0..1023)")
        ax.set_ylabel("query index")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    for ax in axes[n:]:
        ax.axis("off")
    fig.suptitle("32x32 AR brain (d512 x 10, T=1024, causal): mean attention over 64 val images x 8 heads", fontsize=14)
    fig.tight_layout(rect=[0, 0, 1, 0.985])
    fig.savefig(OUT_ATTN, dpi=110)
    plt.close(fig)

    pos = np.arange(T - 1)
    fig, ax1 = plt.subplots(figsize=(15, 4.8))
    ax1.plot(pos, ent_m.numpy(), color="tab:red", lw=1.1)
    ax1.set_xlabel("position i (predicts token i+1)")
    ax1.set_ylabel("entropy (bit)", color="tab:red")
    ax1.tick_params(axis="y", labelcolor="tab:red")
    ax2 = ax1.twinx()
    ax2.plot(pos, (top1_m * 100).numpy(), color="tab:blue", lw=1.1)
    ax2.set_ylabel("top-1 hit % (teacher forced)", color="tab:blue")
    ax2.tick_params(axis="y", labelcolor="tab:blue")
    for r in range(1, G):
        ax1.axvline(r * G - 0.5, color="gray", lw=0.3, alpha=0.45)
    ax1.set_title("32x32 AR brain (d512 x 10): per-position confidence on real sequences (64 val images)", fontsize=13)
    fig.tight_layout()
    fig.savefig(OUT_CONF, dpi=110)
    plt.close(fig)

    out = {"ckpt": CKPT, "cfg": {k: getattr(cfg, k) for k in ("d_model", "n_layer", "n_head", "n_kv_head", "total_tokens", "vocab_size", "grid", "mask_mode", "use_bos") if hasattr(cfg, k)},
           "loop_cfg": {k: _lc.get(k) for k in ("loop_start", "loop_end", "loop_L", "loop_L_max", "step_enc", "cross_res")},
           "n_val": NVAL, "patch_max_abs_dlogit": d, "captures": [[int(t), int(nn)] for t, nn in order],
           "attn_stats": stats, "rows": rows_sum,
           "total": {"entropy_bits": float(ent_pos.mean()), "top1": float(top1.mean()), "ce": float(ce_pos.mean())},
           "per_pos_entropy": [float(v) for v in ent_m], "per_pos_top1": [float(v) for v in top1_m]}
    json.dump(out, open(OUT_JSON, "w", encoding="utf-8"), indent=1)
    log("[brain32] saved %s / %s / %s  (%.0fs)" % (OUT_ATTN, OUT_CONF, OUT_JSON, time.time() - t0))


if __name__ == "__main__":
    main()
