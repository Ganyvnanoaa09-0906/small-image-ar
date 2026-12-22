# small-image-ar

一个**小型自回归图像模型**的完整开源实现：VQ-VAE 分词器 + 自回归 Transformer + 分层（粗→细）生成 + 跨机流水线训练。

面向的场景是「**在普通 CPU 上把整条链路跑通并研究清楚**」——不是追求 SOTA。整个模型默认配置约 3600 万参数，单机 CPU 即可训练与推理。

## 组成

```
model/
  small_image_model_v2.py   AR 主体：条件注入、2D 位置编码、Gen/Think 因子化头、KV Cache
  small_vqvae.py            VQ-VAE 分词器（训练 + encode/decode），256/512/1024 码本
  ms_vq.py                  多尺度 VQ（备选分词器）
  loop_transformer.py       循环 Transformer 变体
  l3_ffn.py                 FFN 变体（AR 主体无条件 import）
  enable_fused.py           融合内核开关（可选，需要 bitsandbytes-cpu）
  fused_cpu.py              融合 RMSNorm 的 ctypes 绑定（可选）
train.py                    训练器（GPU/CPU 通用，--fused 1 启用融合核）
tools/
  eval_full.py              CE / bits-per-token / top-1 + 四行出图对照
  eval_coarse.py            粗层评估
  verify_cond.py            条件是否真的生效（正确/打乱/全零三组对照）
  cross_eval.py             cross-attn 条件版本
  hier_sample.py            粗层 + 二级端到端出图
  make_256.py               码本重映射/对比
  pipeline_parallel.py      跨机流水线并行训练（两台机器各跑一半层）
  dist_local_sgd.py         流水线/本地 SGD 辅助
```

## 快速开始

```bash
pip install torch numpy pillow torchvision psutil   # psutil 仅 VQ-VAE 训练用

# 1) 先训一个 VQ-VAE 分词器（把图片目录换成你的数据）
python -m model.small_vqvae --data <images_dir> --out out/vqvae --steps 20000 \
    --n-codes 256 --embed-dim 64 --size 256

# 2) 把图片编码成 token 序列
python -m tools.make_256 --vq out/vqvae/ckpt_last.pt --images <images_dir> --out out/tokens.pt

# 3) 训练 AR 模型
python train.py --tokens out/tokens.pt --out out/ar --steps 20000 \
    --d-model 384 --n-layer 8 --n-head 8 --n-kv-head 4 --bs 8 --lr 3e-4 --vocab 256 --fused 1

# 4) 评估（指标 + 四行出图对照）
python tools/eval_full.py --ckpt out/ar/ckpt_last.pt --vq out/vqvae/ckpt_last.pt \
    --tokens out/tokens.pt --out out/eval.png
```

路径默认落在仓库内的 `data/`、`weights/`、`ckpt/`、`out/`，也可以用环境变量覆盖：
`AR_TOKENS`、`AR_TOKENS_COARSE`、`AR_TOKENS_COND`、`AR_VQ`、`AR_REALSTATS`、`AR_OUT`、`AR_TORCH_HOME`。

## 指标怎么读（很重要）

- **bits/token = CE / ln2**。换码本大小（1024→256）时**只有这个指标可比**，直接比 CE 会得出反向结论。
- **teacher-forced top-1**：逐 token 命中率，衡量局部拟合。
- **realness**：与真实图 ResNet18 特征均值的距离，真实基线约 0.5876，**好图 < 0.68**。
- **四行对照**（贪婪 / 采样 / 前缀续画 / 真实 token 解码）是判断"能不能出图"的黄金标准：
  只有"真实 token 解码"这一行才是分词器的上限参照；没有它无法区分是模型差还是分词器差。

## 踩过的坑（按踩的顺序）

1. `--fused 1` 必须在**建模型之前**调用，否则融合核不生效，速度慢约 35%。
2. `bs ≤ 8` 是**纯 CPU 训练**的约束（内存/线程），GPU 上 bs 32 正常。
3. 长时间训练建议用计划任务/服务启动——在 Windows + 桌面环境里，父进程退出会连带杀掉子进程。
4. `mask_mode` 等架构项必须**在建模型之前**写进 config：曾经把它硬编码成 causal，导致两套掩码实验的权重逐位相同，结论全废。
5. 2D 位置编码要求 `T ≤ grid²`；做"条件带"（`--cond-len K`）时必须重排 `model.order`，把 K 个条件 token 放到各自块的左上角坐标上，且 K 要是完全平方数。
6. 贪婪解码出整块纯色、高温出噪声——两者同时出现说明模型只学到边际统计，不是采样参数的问题。
7. `from_pretrained` 式加载别人的 VQ 后再 k-means 量化基本无效，要训专用 VQ。

## Flow Matching 64×64（v0.3 最终）

继 AR（v0.1）之后的新路线：**像素空间 rectified flow + 6.56M 小 UNet**，64×64，30k 张 VQ 解码图。**4k 步起首见人形构图**；20k 步完成（MSE 1.40 → ~0.17，单卡 36 分钟）。

![flow64](docs/flow64/samples_020000.png)

- 权重：Release **v0.3-flow64-final** — `small-image-flow64_v0.3_step20000.pt`（最终 20k，EMA，52.6MB）、`small-image-flow64_v0.3_step10000.pt`；旧 `v0.2-flow64` = step 5000 快照
- 采样：`python flow64/sample_flow64.py --ckpt weights/small-image-flow64_v0.3_step20000.pt --out out/flow64.png --n 64`
- 训练：`python flow64/train_flow64.py --data gan_data_64.npy --steps 20000 --bs 64 --out runs/flow64`
- 进展 & 开颅（CLIP 分数、感受野、去噪轨迹）：见 [MODEL_CARD.md](MODEL_CARD.md) 的 Flow Matching 64×64 一节

## Flow Matching 128×128（v0.4）

flow64 的升分辨率版：同 rectified flow 配方，UNet 加深一级（**16.83M 参数**，128×128，30k 张，20k 步 / 2.06h，MSE 1.49 → ~0.10）。**4k 步起人形，10k/20k 更清楚——仍是厚涂人物画、脸糊**。

![flow128](docs/flow128/samples_020000.png)

- 权重：Release **v0.4-flow128** — `small-image-flow128_v0.4_step20000.pt`（EMA，134.7MB）
- 采样：`python flow128/sample_flow128.py --ckpt weights/small-image-flow128_v0.4_step20000.pt --out out/flow128.png --n 64`
- 训练：`python flow128/train_flow128.py --data gan_data_128.npy --size 128 --steps 20000 --bs 64 --out runs/flow128`
- CLIP person-score：20k **+0.0227**（flow64 20k +0.0185；真图 64×64 +0.0306）；样张见 docs/flow128/

## 权重 v0.1（发布）

详见 [MODEL_CARD.md](MODEL_CARD.md)。权重不在 git 仓库里，在 GitHub Release **v0.1** 的 assets：

- `small-image-ar_v0.1_d512x10_k1024.pt` — AR 模型（30.5M，d512×10，vocab 1024，T=1024，**VAL CE 4.18937**）
- `vqvae_V32_k1024.pt` — VQ-VAE 分词器/解码器（k1024，32×32 → 256×256）
- `v0.1_sample_seed11.png` — 官方样品图

```bash
python tools/sample_ar.py --ckpt weights/small-image-ar_v0.1_d512x10_k1024.pt \
    --vq weights/vqvae_V32_k1024.pt --out out/sample.png --n 16 --seed 11
```

官方样品（seed 11 / T 0.95 / top-k 100）：

![v0.1](docs/v0.1_sample_seed11.png)

⚠️ 诚实提示：它目前只会画「风景感」的油画色团，**画不出可辨认的人脸/人形**。

## 分析笔记

- [`docs/brain32/`](docs/brain32/README.md) — 32×32 AR（d512×10 / T=1024 / causal）的「大脑透视」：每层平均注意力热图（14 个 capture，含 loop 两遍）+ 逐位置熵 / top-1 命中曲线 + 统计 JSON + 探针脚本。看点：前 3 层近均匀 → **block5 最尖（熵 2.98 bit，盯左邻+上行）** → block6/7 改看「右上」→ 末层发散；**每行行首 c0 是末层锚点**。

## 状态

研究代码，未在公开数据集上验证。默认配置 32×32 网格（1024 token）、条件注入支持 `add` / `adaln` / `cross` 三种模式。

## 许可

MIT，见 `LICENSE`。
