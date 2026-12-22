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

---

## Flow Matching 64×64（flow64 · v0.2 起步 → v0.3 最终）

> 2026-12-21 晚：AR / GAN 之后换的第三条路。**第一次在从零生成里看到「人形构图」**；当晚 20k 步训练完成。

- **范式**：像素空间 Rectified Flow（flow matching）——x_t = (1−t)x₀ + t·x₁（x₀~N(0,1)，x₁=真实图），UNet 预测速度 v = x₁ − x₀；采样 Euler 32 步从噪声积分到数据。
- **模型**：小 UNet，**6.56M 参数**（Conv ResBlock + GroupNorm + SiLU + 时间正弦嵌入；64→32→16→8→16→32→64；通道 64/128/192/256）。
- **数据**：v4full 的随机 30,000 张，编成 64×64 像素图（VQ 解码回 256×256 再 area 下采样；非原始 jpeg）。
- **训练**：bs 64，Adam lr 2e-4（cosine→1e-5，warmup 200），EMA 0.999；**20,000 步 / 36.2 分钟（单卡 MTT S4000）**；MSE 1.40 → ~0.17（8–10k 后走平）。
- **进展**：2k 五彩纹理 → **4k 出现站姿人形轮廓** → 6k 人形+衣着+背景 → 10k/20k 更清楚（仍是厚涂、脸糊）。

| step 6000 | step 10000 | step 20000（最终）|
|---|---|---|
| ![6k](docs/flow64/samples_006000.png) | ![10k](docs/flow64/samples_010000.png) | ![20k](docs/flow64/samples_020000.png) |

- **量化（CLIP ViT-B/32 person-score，7 人 vs 8 景物 prompts，每档 64 张）**：2k −0.0084 → 4k −0.0017 → 6k +0.0094 → 8k +0.0151 → 10k +0.0148 → **20k +0.0185**；真实 64×64 同分辨率对照 +0.0306；旧 AR 12k −0.0186、100k −0.0142。P(person)：20k 0.688 vs 真图 0.909。
- **开颅**（`_flow64_probe.py`；图：docs/flow64/flow20k_traj.png、flow20k_erf.png）：去噪轨迹 t=0 噪声 → t≈0.3 轮廓 → t≈0.5 人形立住 → t=0.75–1 细化；有效感受野 **高噪看全局（r≤4 仅 34% 能量、r≤16 72%）、低噪看局部（r≤4 76%）**，5k→20k 几乎不变（多尺度骨架 5k 定形）。
- **权重（Release）**：
  - `v0.3-flow64-final`：`small-image-flow64_v0.3_step20000.pt`（**最终 20k，EMA**）+ `small-image-flow64_v0.3_step10000.pt`（10k 中间点）
  - `v0.2-flow64`：`small-image-flow64_v0.2_step5000.pt`（5k 快照）
  - 每个 ckpt 含 `model` + `ema` 两份 state_dict（52.6MB）。
- **用法**：
  ```bash
  python flow64/sample_flow64.py --ckpt weights/small-image-flow64_v0.3_step20000.pt \
      --out out/flow64.png --n 64 --steps 32 --seed 12345
  ```
- **诚实说明**：64×64 分辨率；20k 步最终形态仍是**印象派厚涂风的人物构图**——能看出人形/衣着/构图，但五官糊、**没有可辨认的脸/身份**，不是任何真人的肖像，别当真人图用。训练脚本：`flow64/train_flow64.py`。128×128 版本在训（另发）。

## Flow Matching 128×128（flow128 · v0.4）

> flow64 的升分辨率版：同样的 rectified flow 配方，UNet 加深一级。

- **模型**：泛化 UNet 128×128，**16.83M 参数**（`UNet(size=128, c0=64, mult=(1,2,3,4,6))`，通道 64/128/192/256/384；ResBlock = GroupNorm(8)+SiLU+Conv3×3 + 时间嵌入 Linear）。
- **数据**：`gan_data_128.npy`（30,000 张：v4full 的 VQ-256 解码 → area 下采样 128）；bs 64，lr 2e-4 cosine→1e-5，warmup 200，EMA 0.999，20k 步。
- **训练**：MTT S4000 单卡，~2.65 步/秒，**20000 步 7418.7s（2.06h）**；MSE 1.49 → ~0.09–0.10。
- **进展**：2k 纹理 → **4k 起人形** → 10k 更清楚 → 20k 最终。**仍是厚涂/印象派**：能看出人、衣着、发型轮廓；五官是色块，**没有可辨认的脸/身份**。
- **量化（CLIP ViT-B/32 person-score，7 人 vs 8 景物 prompts，64 张/档）**：4k −0.0017 → 8k +0.0151 → 10k +0.0148（max .0456）→ **20k +0.0227（max .0517）**；对照：flow64 20k +0.0185；真图 64×64 +0.0306；真图 256 +0.0421。
- **权重（Release v0.4-flow128）**：`small-image-flow128_v0.4_step20000.pt`（EMA，134.7MB，含 model+ema 两份 state_dict）。
- **用法**：
  ```bash
  python flow128/sample_flow128.py --ckpt weights/small-image-flow128_v0.4_step20000.pt \
      --out out/flow128.png --n 64 --steps 32 --seed 12345
  ```
- **训练**：`python flow128/train_flow128.py --data gan_data_128.npy --size 128 --steps 20000 --bs 64 --out runs/flow128`
- **样张**：docs/flow128/samples_{002000,004000,006000,008000,010000,012000,020000}.png
- **诚实说明**：128×128 分辨率；厚涂风人物构图；没有可辨认的脸/身份；不是任何真人肖像，别当真人图用。
