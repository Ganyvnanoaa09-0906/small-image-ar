# -*- coding: utf-8 -*-
"""_make_256.py — 换码本：1024 → 256（k-means 聚类现有码字，token 即时重映射）。

为什么可以这样做：
  码本只有 1024 个 64 维向量，把它们聚成 256 类，就得到"粗码本"；
  每个旧 token 通过 LUT 映射到最近的粗质心 ⇒ 全部 10 万张图不用重新编码。
  解码时把粗码本替换进同一个 decoder 即可（embed_dim=64 不变）。

产出：
  <data>/_dataset_vol1\tokens_32_v4full_k256.pt    （101,857×1024 int16）
  ./out/_vqvae_V32_k256.pt                              （可被 vqvae_from_ckpt 读的 ckpt）
  ./out/_k256_report.txt                                （重建质量 + 信息量对比）
"""

import os as _os, sys as _sys  # 让模式与工具脚本找到 model/
_here = _os.path.dirname(_os.path.abspath(__file__))
_sys.path.insert(0, _os.path.join(_here, "..", "model"))
ROOT = _os.path.dirname(_here)


def _p(env, *parts):
    """环境变量优先；否则落在仓库内的默认位置。"""
    return _os.environ.get(env, _os.path.join(ROOT, *parts))

import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

LIB = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "model")
sys.path.insert(0, LIB)
from small_vqvae import vqvae_from_ckpt  # noqa: E402

VQ = _p("AR_VQ_V32", "weights", "vqvae_v32.pt")
TOK = _p("AR_TOKENS_1024", "data", "tokens_1024.pt")
OUT_TOK = _p("AR_TOKENS", "data", "tokens_k256.pt")
OUT_VQ = _p("AR_VQ", "weights", "vqvae_k256.pt")
OUT_IMG = _os.path.join(_p("AR_OUT", "out"), "k256_compare.png")
REPORT = _os.path.join(_p("AR_OUT", "out"), "k256_report.txt")
K = 256
ITERS = 60


def log(m, fp=None):
    print(m, flush=True)
    if fp:
        fp.write(str(m) + "\n")
        fp.flush()


def kmeans(X, k, iters=60, seed=0):
    """极简 k-means（X: (N,D) float32），返回 (centroids (k,D), labels (N,))"""
    rng = np.random.RandomState(seed)
    N = X.shape[0]
    # k-means++ 初始化（挑分散的初始点）
    idx = [rng.randint(N)]
    d2 = ((X - X[idx[0]]) ** 2).sum(1)
    for _ in range(k - 1):
        p = d2 / d2.sum()
        nxt = rng.choice(N, p=p)
        idx.append(nxt)
        d2 = np.minimum(d2, ((X - X[nxt]) ** 2).sum(1))
    C = X[idx].copy()
    labels = np.zeros(N, dtype=np.int64)
    for it in range(iters):
        dist = ((X[:, None, :] - C[None, :, :]) ** 2).sum(-1)   # (N,k)
        labels = dist.argmin(1)
        newC = C.copy()
        for j in range(k):
            m = labels == j
            if m.any():
                newC[j] = X[m].mean(0)
        shift = float(np.abs(newC - C).max())
        C = newC
        if shift < 1e-5:
            break
    return C.astype(np.float32), labels


def hf_energy(x):
    k = torch.tensor([[0., 1, 0], [1, -4, 1], [0, 1, 0]]).view(1, 1, 3, 3)
    g = F.conv2d(x.mean(1, keepdim=True), k, padding=1)
    return float(g.pow(2).mean())


def main():
    fp = open(REPORT, "w", encoding="utf-8")
    torch.set_num_threads(5)
    vq, ck = vqvae_from_ckpt(VQ)
    vq.eval()
    cb = vq.vq.codebook.weight.detach().clone()          # (1024, 64)
    log("原码本 %s ｜ embed_dim %d" % (tuple(cb.shape), cb.shape[1]), fp)

    # ---- k-means 聚类码字 ----
    X = cb.numpy().astype(np.float32)
    t0 = time.time()
    C, labels = kmeans(X, K, ITERS)
    # 重排：让新码按出现频率？这里简单按 k-means 标签顺序
    # 旧码 → 新码 LUT
    LUT = torch.tensor(labels, dtype=torch.long)
    # 量化误差
    err = float(np.abs(X - C[labels]).mean())
    log("k-means：1024 → %d 类，%d 次迭代，%.1f s ｜ 平均码字误差 %.4f" % (
        K, ITERS, time.time() - t0, err), fp)
    sizes = np.bincount(labels, minlength=K)
    log("粗码本使用率：%d/%d 类（最空 %d 个旧码并入同一类）" % (
        int((sizes > 0).sum()), K, int(sizes.max())), fp)

    # ---- 新码本 + 新 ckpt ----
    vq2, ck2 = vqvae_from_ckpt(VQ)
    sd = vq2.state_dict()
    new_w = torch.tensor(C, dtype=torch.float32)
    sd["vq.codebook.weight"] = new_w
    out = dict(ck2)
    out["model"] = sd
    out["n_codes"] = K
    out["k_remap_from"] = 1024
    out["kmeans_err"] = err
    torch.save(out, OUT_VQ)
    log("新 ckpt 已存 %s（%.0f MB）" % (OUT_VQ, os.path.getsize(OUT_VQ) / 1e6), fp)

    # ---- token 重映射 ----
    tok = torch.load(TOK, map_location="cpu", weights_only=False).long()
    log("原 token %s" % (tuple(tok.shape),), fp)
    tok2 = LUT[tok.reshape(-1)].reshape(tok.shape)
    torch.save(tok2.to(torch.int16), OUT_TOK + ".tmp")
    os.replace(OUT_TOK + ".tmp", OUT_TOK)
    log("新 token 已存 %s（%.0f MB，int16）" % (OUT_TOK, os.path.getsize(OUT_TOK) / 1e6), fp)
    api_new = float(np.exp(-np.mean(np.log(np.maximum(np.bincount(
        tok2.reshape(-1).numpy(), minlength=K) / tok2.numel(), 1e-12)))))
    api_old = float(np.exp(-np.mean(np.log(np.maximum(np.bincount(
        tok.reshape(-1).numpy(), minlength=1024) / tok.numel(), 1e-12)))))
    log("每 token 有效类别数：原 1024 码本 = %.1f ｜ 新 %d 码本 = %.1f" % (
        api_old, K, api_new), fp)

    # ---- 信息量 & 重建质量对比 ----
    log("", fp)
    log("=== 重建质量对比（同一 decoder，8 张真实图）===", fp)
    files = sorted(__import__("glob").glob(_p("AR_IMAGES", "images", "*.jpg")))[:400]
    rng = np.random.RandomState(1)
    sel = [files[i] for i in rng.choice(len(files), 8, replace=False)]
    ps_o, ps_n, hf_o, hf_n, hf_t = [], [], [], [], []
    imgs_o, imgs_n, imgs_t = [], [], []
    for p in sel:
        im = Image.open(p).convert("RGB").resize((256, 256), Image.BICUBIC)
        a = torch.from_numpy(np.array(im)).float().permute(2, 0, 1).unsqueeze(0) / 255.0
        x = a * 2 - 1
        with torch.no_grad():
            _, idx, _ = vq(x)
            zo = vq.vq.codebook.weight[idx.reshape(-1)].view(1, 32, 32, -1).permute(0, 3, 1, 2).contiguous()
            rec_o = vq.dec(zo).clamp(-1, 1)
            idx2 = LUT[idx.reshape(-1)]
            zn = new_w[idx2].view(1, 32, 32, -1).permute(0, 3, 1, 2).contiguous()
            rec_n = vq.dec(zn).clamp(-1, 1)
        x01 = (x + 1) / 2
        ro = (rec_o + 1) / 2
        rn = (rec_n + 1) / 2
        ps_o.append(10 * np.log10(1 / max(float(F.mse_loss(x01, ro)), 1e-10)))
        ps_n.append(10 * np.log10(1 / max(float(F.mse_loss(x01, rn)), 1e-10)))
        hf_t.append(hf_energy(x01)); hf_o.append(hf_energy(ro)); hf_n.append(hf_energy(rn))
        imgs_t.append(x01[0]); imgs_o.append(ro[0]); imgs_n.append(rn[0])
    log("  原 1024 码本：PSNR %.2f dB ｜ 高频保留 %.0f%%" % (
        float(np.median(ps_o)), 100 * np.mean(hf_o) / np.mean(hf_t)), fp)
    log("  新  %d 码本：PSNR %.2f dB ｜ 高频保留 %.0f%%" % (
        K, float(np.median(ps_n)), 100 * np.mean(hf_n) / np.mean(hf_t)), fp)
    log("  信息量：原 %.0f bit/图（1024 token × log2(1024)）→ 新 %.0f bit/图（−%.0f%%）" % (
        1024 * 10, 1024 * 8, 100 * (1 - 8 / 10)), fp)

    # 三行对比图
    S = 256
    sheet = Image.new("RGB", (S * 8, S * 3), (255, 255, 255))
    for i in range(8):
        for r, arr in enumerate((imgs_t, imgs_o, imgs_n)):
            sheet.paste(Image.fromarray((arr[i].permute(1, 2, 0).numpy() * 255).astype(np.uint8)), (i * S, r * S))
    sheet.save(OUT_IMG)
    log("对比图已存 %s（行：原图 / 1024 码本重建 / %d 码本重建）" % (OUT_IMG, K), fp)
    log("", fp)
    log("=== n-gram 可预测性（越小越好预测）===", fp)
    for tag, t, v in (("1024 码本", tok, 1024), (("%d 码本" % K), tok2, K)):
        flat = t.reshape(-1).numpy()
        uni = np.bincount(flat, minlength=v) / flat.size
        # 一元 CE
        ce1 = float(-np.mean(np.log(np.maximum(uni[flat], 1e-12))))
        # 二元 CE（同图内相邻 token）
        a = t[:, :-1].reshape(-1).numpy()
        b = t[:, 1:].reshape(-1).numpy()
        cnt = np.zeros((v, v), dtype=np.float64)
        np.add.at(cnt, (a, b), 1.0)
        pa = cnt / np.maximum(cnt.sum(1, keepdims=True), 1)
        ce2 = float(-np.mean(np.log(np.maximum(pa[a, b], 1e-12))))
        log("  %-10s 一元 CE %.4f ｜ 二元 CE %.4f" % (tag, ce1, ce2), fp)
    fp.close()


if __name__ == "__main__":
    main()
