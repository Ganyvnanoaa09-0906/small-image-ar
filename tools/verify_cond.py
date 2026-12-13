# -*- coding: utf-8 -*-
"""_verify_cond.py — 验证第二级模型【真的在用】粗 token 条件（不是忽略它）。

方法：同一批细 token，分别配
  ① 正确的粗 token
  ② 打乱的粗 token（批内置换）
  ③ 全零粗 token（无效条件）
比较三者的损失。若模型真的用了条件，① 应明显低于 ②③。

用法：python _verify_cond.py --ckpt ./out/_cond_ar\\ckpt_500.pt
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

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "model"))
import loop_transformer as LT  # noqa: E402
import small_image_model_v2 as M  # noqa: E402

COND = _p("AR_TOKENS_COND", "data", "tokens_cond_64_1024_k256.pt")
LOG = _os.path.join(_p("AR_OUT", "out"), "verify_cond.log")


def log(m):
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(str(m) + "\n")
    print(m, flush=True)


def build_order(grid, cond_len):
    side = int(round(cond_len ** 0.5))
    step = max(1, grid // side)
    coarse = [(i * step) * grid + (j * step) for i in range(side) for j in range(side)]
    return torch.tensor(coarse + list(range(grid * grid)), dtype=torch.long)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--n", type=int, default=8)
    a = ap.parse_args()
    torch.set_num_threads(3)
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    cd = dict(ck["cfg"])
    fset = set(M.SmallImageConfigV2.__dataclass_fields__.keys())
    cfg = M.SmallImageConfigV2(**{k: v for k, v in cd.items() if k in fset})
    m = M.SmallARImageModelV2(cfg)
    m.load_state_dict(ck["model"], strict=False)
    m.eval()
    K = 64
    m.order = build_order(cfg.grid, K)
    log("[verify] ckpt=%s ｜ T=%d ｜ cond=%d ｜ vocab=%d" % (
        a.ckpt, cfg.total_tokens, K, cfg.vocab_size))

    t = torch.load(COND, map_location="cpu", weights_only=False).long()
    val = t[-a.n:]
    fine = val[:, K:]
    coarse = val[:, :K]

    def loss_with(cond):
        seq = torch.cat([cond, fine], dim=1)
        with torch.no_grad():
            lg = m.forward_logits(seq)[1][0]
            return float(F.cross_entropy(lg[:, K - 1:-1].reshape(-1, cfg.vocab_size),
                                         fine.reshape(-1)))

    l_ok = loss_with(coarse)
    perm = torch.randperm(a.n)
    l_shuf = loss_with(coarse[perm])
    l_zero = loss_with(torch.zeros_like(coarse))
    l_none = K  # 无意义的占位
    log("[verify] 正确粗 token CE = %.4f" % l_ok)
    log("[verify] 打乱粗 token CE = %.4f（Δ = %+.4f）" % (l_shuf, l_shuf - l_ok))
    log("[verify] 全零粗 token CE = %.4f（Δ = %+.4f）" % (l_zero, l_zero - l_ok))
    verdict = "条件生效 ✓" if (l_shuf - l_ok) > 0.02 else "条件可能被忽略 ✗（差异太小）"
    log("[verify] 判据（打乱后 CE 至少高 0.02）⇒ %s" % verdict)


if __name__ == "__main__":
    main()
