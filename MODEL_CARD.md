# small-image-ar v0.1 — 模型卡（Model Card）

> 一个 30.5M 参数的小型自回归图像模型。**它很爱画风景。**

## 是什么

| 项 | 值 |
|---|---|
| 架构 | Looped Transformer：d_model=512, n_layer=10, n_head=8, n_kv_head=4, ffn=2048；block 4–7 循环 L=2（step 编码 + cross-res）；2D 行/列位置嵌入；`use_bos=False`；causal |
| 分词器 | 仓库自带 VQ-VAE（`vqvae_V32`，码本 1024，每图 32×32 = 1024 token，解码回 256×256） |
| 参数量 | ≈ 30.5M（AR 主体） |
| 训练数据 | ≈ 101,857 张微博 cosplay 图片（**不随权重分发**），编码为 `tokens_32_v4full_k1024` |
| 训练 | 12,000 步，batch 8，AdamW，lr 5e-5 → 1e-6（cosine），warmup 100，AMP fp16，单卡 V100 |
| 验证 | **VAL CE = 4.18937 nats/token**（≈ 6.04 bits/token），全量 554 张 val 图 |
| 许可 | MIT（与仓库一致） |

## 怎么用

权重在 GitHub Release **v0.1** 的 assets 里：

| asset | 说明 |
|---|---|
| `small-image-ar_v0.1_d512x10_k1024.pt` | AR 模型（≈116 MB） |
| `vqvae_V32_k1024.pt` | VQ-VAE 分词器/解码器（≈58 MB） |
| `v0.1_sample_seed11.png` | 官方样品图（见下） |

```bash
pip install torch numpy pillow
# 用仓库的 model/ 代码即可（已验证：missing=0 unexpected=0）
python tools/sample_ar.py \
    --ckpt weights/small-image-ar_v0.1_d512x10_k1024.pt \
    --vq   weights/vqvae_V32_k1024.pt \
    --out  out/sample.png --n 16 --temp 0.95 --topk 100 --seed 11
```

输出为 `cols=4` 的拼图（每张 256×256）。有 GPU 自动用 GPU；纯 CPU 也能跑但慢。
采样参数：`--temp 0.95 --topk 100` 是常用设置；`--greedy` 会出纯色块/条纹，别怪模型。

## 它画出来什么样（诚实版）

官方样品（seed 11，4×4）：

![v0.1 sample](docs/v0.1_sample_seed11.png)

- 主要是**油画风色团**：蓝青海面、紫/粉色云、橙红火焰与岩、白/粉糊团、绿/黄横条纹……
- 量化看很像「风景照」：上亮下暗（顶-底亮度差 +23），横向条带梯度能量是纵向的 1.46 倍（真实 cos 图是 0.78），底部偏蓝（「水」），顶部亮（「天/云」）。
- **不能生成可辨认的人脸 / 人形 / 文字。** 数据里明明是 cos 小姐姐，它只学会了背景与色块的统计。

## 已知局限（研究笔记，详见 docs/brain32/）

- **开颅**（注意力热图 + 置信度）：注意力几乎全是局部复制（左邻 .25 / 上行 .14）；前 3 层近均匀，block5 最尖（熵 2.98 bit），后几层转看右上；没有全局语义回路。行首熵锯齿明显。
- **条件引导没用**：8×8 粗 token（k256）加性嵌入 ΔCE 0.0044；cross-attn Δ0.0017；16×16 k1024 细条件（256 token）cross-attn Δ0.0011 —— 模型基本无视条件。
- **辅助监督 / 微调 / RL 都没用**：8×8 粗 token aux、肤色热图头、露肤子集微调、露肤 top20% 从零重训、GRPO、KTO 全没把人形逼出来（细节在技术报告 A.205–A.214）。
- **翻序采样失败**：推理时把扫描顺序上下翻转 / 180° / 列优先 → 全塌成纯色与横条纹（扫描顺序是训练时焊死的）。
- **分词器不是瓶颈**：真实近景 cos 图的 VQ 解码能认脸（oracle），是 AR 学不会。
- **100k 步续训结果见 release notes / 仓库更新**（训练中）。

## 偏差、伦理与安全

- 训练数据来自公开微博 cosplay 图片，**只发布权重，不发布图片/数据**；如你有顾虑请勿下载。
- 模型可能继承训练数据的偏差（人物、服装、肤色分布），输出只应用于研究/娱乐。
- 请勿把本模型输出用于冒充真人、人肉、深度伪造或其他违法用途。它目前也画不出人来。

## 许可

MIT，见 [LICENSE](LICENSE)。
