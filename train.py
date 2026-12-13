
# -*- coding: utf-8 -*-
"""ar_gpu_train.py — 30M AR 的 GPU 版训练器（V100/3090 通用）。

和 CPU 版（ar_loop3_train.py）同一模型、同一判据，只是搬到 cuda + 大 batch + AMP。
用法：
    python ar_gpu_train.py --tokens tokens_merged.pt --steps 20000 --bs 32 --lr 3e-4
"""
import os as _os, sys as _sys  # model/ 与本文件同级
_here = _os.path.dirname(_os.path.abspath(__file__))
_sys.path.insert(0, _os.path.join(_here, "model"))
import argparse, json, math, os, sys, time
import torch, torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import small_image_model_v2 as M
import loop_transformer as LT


def unwrap(o):
    while isinstance(o, (tuple, list)):
        o = o[0]
    return o


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tokens', required=True)
    ap.add_argument('--ckpt', default='')
    ap.add_argument('--out', default='runs/ar')
    ap.add_argument('--steps', type=int, default=20000)
    ap.add_argument('--bs', type=int, default=32)
    ap.add_argument('--lr', type=float, default=3e-4)
    ap.add_argument('--lr-min', type=float, default=1e-5)
    ap.add_argument('--warmup', type=int, default=500)
    ap.add_argument('--val-n', type=int, default=256)
    ap.add_argument('--ckpt-every', type=int, default=1000)
    ap.add_argument('--log-every', type=int, default=20)
    ap.add_argument('--accum', type=int, default=1, help='梯度累积步数（显存不够时用）')
    ap.add_argument('--amp', type=int, default=1,
                    help='0=fp32, 1=fp16+GradScaler（V100/3090 推荐）, 2=bf16（仅 Ampere+）')
    ap.add_argument('--ss-p', type=float, default=0.0, help='自生成前缀概率（scheduled sampling）')
    ap.add_argument('--ss-ramp', type=int, default=2000)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--use-bos', type=int, default=0,
                    help='1=前置可学习 BOS（修"永远不预测第一个 token"的旧路径问题，须从零训）')
    ap.add_argument('--vocab', type=int, default=1024, help='码本大小（换码本实验，如 256）')
    ap.add_argument('--mask-mode', default='', help='causal/full/local2d/block/msa/msblock')
    ap.add_argument('--local2d-r', type=int, default=0, help='local2d 窗口半径（0=默认）')
    ap.add_argument('--local2d-mode', default='', help='slide/rowband/dilated（local2d 的窗口形状）')
    ap.add_argument('--local2d-stride', type=int, default=0, help='dilated 模式的采样步长')
    ap.add_argument('--nbr-fuse', type=int, default=0, help='1=邻居融合')
    ap.add_argument('--nbr-window', type=int, default=0, help='邻居融合窗口')
    ap.add_argument('--use-l3', type=int, default=0, help='1=L3 FFN（1-gram）')
    ap.add_argument('--fused', type=int, default=0, help='1=启用 enable_fused 融合内核（RMSNorm/SwiGLU/残差）')
    ap.add_argument('--cond-len', type=int, default=0,
                    help='分层第二级：前 K 个 token 是已知条件，损失只算在其后（数据需为 K+T 列）')
    ap.add_argument('--cond-inject', type=str, default='prefix',
                    help='条件注入方式：prefix=前置 token 段 ｜ cross=每层 cross-attention（需 --cond-tokens）')
    ap.add_argument('--cond-tokens', type=str, default='',
                    help='cross 注入时的条件 token 文件（N×64 粗 token，与训练数据行对齐）')
    ap.add_argument('--d-model', type=int, default=0)
    ap.add_argument('--n-layer', type=int, default=0)
    ap.add_argument('--n-head', type=int, default=0)
    ap.add_argument('--n-kv-head', type=int, default=0)
    ap.add_argument('--ffn-dim', type=int, default=0)
    ap.add_argument('--loop-l', type=int, default=0, help='覆盖 loop_L（0=跟随 ckpt）')
    ap.add_argument('--loop-random', type=int, default=0, help='1=训练时 L~U{1..L_max}（随机循环轮数，支撑推理弹性 L）')
    ap.add_argument('--loop-step-scale', type=float, default=0.0, help='步编码初始化标准差（>0 让各轮天生可分；0=旧行为零初始化）')
    ap.add_argument('--loop-gate-bias', type=float, default=-4.0, help='跨轮门初始 bias（-4=几乎关；0=默认开 sigmoid0.5）')
    ap.add_argument('--token-order', default='', help='raster|zorder，空=跟随 ckpt')
    ap.add_argument('--grid', type=int, default=0, help='0=follow ckpt; 64=512px(4096 token)')
    ap.add_argument('--from-scratch', type=int, default=0)
    a = ap.parse_args()

    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    torch.manual_seed(a.seed)
    os.makedirs(a.out, exist_ok=True)
    logf = open(os.path.join(a.out, 'train.jsonl'), 'a', encoding='utf-8')

    tok = torch.load(a.tokens, map_location='cpu', weights_only=False).long()
    n_val = min(a.val_n, max(1, tok.shape[0] // 50))
    tr, va = tok[:-n_val], tok[-n_val:]
    print('[gpu] tokens=%s train=%d val=%d T=%d dev=%s'
          % (tuple(tok.shape), tr.shape[0], va.shape[0], tok.shape[1], dev), flush=True)

    # ---- cross 注入：条件 token 不进序列，而是每层 cross-attention 去读 ----
    ctr = cva = None
    if getattr(a, 'cond_inject', 'prefix') == 'cross':
        assert a.cond_tokens, 'cross 注入必须给 --cond-tokens'
        ct = torch.load(a.cond_tokens, map_location='cpu', weights_only=False).long()
        assert ct.shape[0] == tok.shape[0], (ct.shape, tok.shape)
        ctr, cva = ct[:-n_val], ct[-n_val:]
        print('[gpu] 条件注入=cross ｜ 条件 token %s ｜ 每层 cross-attn'
              % (tuple(ct.shape),), flush=True)

    if getattr(a, 'fused', 0):
        # ★ 必须在【创建模型实例之前】调用（它 patch 类方法，对已建实例也生效但顺序更清晰）
        try:
            import enable_fused
            enable_fused.enable(block=True)
            print('[gpu] 融合内核已启用：RMSNorm + 残差/SwiGLU + block', flush=True)
        except Exception as _e:
            print('[gpu] 融合内核启用失败（继续用 eager）:', _e, flush=True)

    if a.ckpt and os.path.exists(a.ckpt):
        ck = torch.load(a.ckpt, map_location='cpu', weights_only=False)
        cd = dict(ck['cfg'])
        fields = set(M.SmallImageConfigV2.__dataclass_fields__.keys())
        cfg = M.SmallImageConfigV2(**{k: v for k, v in cd.items() if k in fields})
        model = M.SmallARImageModelV2(cfg)
        clu = ck.get('cluster_of'); off = ck.get('offset_of')
        lc = ck.get('loop_cfg')
        if lc is not None:
            model.set_loop(LT.LoopConfig(**{k: lc[k] for k in (
                'loop_start', 'loop_end', 'loop_L', 'loop_L_max', 'step_enc', 'cross_res')
                if k in lc}))
        miss, unexp = model.load_state_dict(ck['model'], strict=False)
        clu = ck.get('cluster_of'); off = ck.get('offset_of')
        print('[gpu] 续训 %s  missing=%d unexpected=%d' % (a.ckpt, len(miss), len(unexp)), flush=True)
    else:
        g = a.grid or 32
        _cl = int(getattr(a, 'cond_len', 0) or 0)
        cfg = M.SmallImageConfigV2(
            d_model=a.d_model or 512, n_layer=a.n_layer or 10,
            n_head=a.n_head or 8, n_kv_head=a.n_kv_head or 4,
            ffn_dim=a.ffn_dim or 2048, grid=g, total_tokens=g * g + _cl,
            vocab_size=int(getattr(a, 'vocab', 1024) or 1024),
            pos_mode='2d', head_mode='flat',
            use_bos=bool(getattr(a, 'use_bos', 0)))
        if getattr(a, 'mask_mode', ''):
            cfg.mask_mode = a.mask_mode
        if getattr(a, 'local2d_r', 0):
            cfg.local2d_r = int(a.local2d_r)
        if getattr(a, 'local2d_mode', ''):
            cfg.local2d_mode = str(a.local2d_mode)
        if getattr(a, 'local2d_stride', 0):
            cfg.local2d_stride = int(a.local2d_stride)
        if getattr(a, 'nbr_fuse', 0):
            cfg.nbr_fuse = True
        if getattr(a, 'nbr_window', 0):
            cfg.nbr_window = int(a.nbr_window)
        if getattr(a, 'use_l3', 0):
            cfg.use_l3 = True
        if getattr(a, 'cond_inject', 'prefix') == 'cross':
            # 复用模型已有的 cond_mode='cross'：每层 CrossAttention 读 64 个粗 token。
            # 粗 token 以 one-hot(256) 形式作为 text_cond 传入，
            # 由 cond_proj=Linear(text_dim, d) 变成条件 embedding 序列。
            cfg.cond_mode = 'cross'
            cfg.text_dim = int(cfg.vocab_size)
            cfg.cond_dropout = 0.0
            print('[gpu] 条件注入：cross-attention（text_dim=%d）' % cfg.text_dim, flush=True)
        print('[gpu] 架构：vocab=%d mask=%s r=%s nbr=%s l3=%s' % (
            cfg.vocab_size, getattr(cfg, 'mask_mode', 'causal'),
            getattr(cfg, 'local2d_r', 0), getattr(cfg, 'nbr_fuse', False),
            getattr(cfg, 'use_l3', False)), flush=True)
        model = M.SmallARImageModelV2(cfg)
        if _cl > 0:
            # 分层第二级：把粗 token 放在各自 4×4 块的左上角坐标上，
            # 后面接细 token 的光栅序 —— 位置编码表大小不变，语义也正确。
            g2 = int(cfg.grid)
            side = int(round(_cl ** 0.5))
            assert side * side == _cl, 'cond_len 必须是完全平方数（如 64=8×8）'
            step = max(1, g2 // side)
            coarse_idx = [(i * step) * g2 + (j * step) for i in range(side) for j in range(side)]
            raster_idx = list(range(g2 * g2))
            assert len(coarse_idx) + len(raster_idx) == cfg.total_tokens
            model.order = torch.tensor(coarse_idx + raster_idx, dtype=torch.long)
            print('[gpu] 条件带：%d 个粗 token（%d×%d, step=%d）+ %d 个细 token' % (
                _cl, side, side, step, g2 * g2), flush=True)
        if cfg.use_bos:
            print('[gpu] 启用 BOS：序列前置可学习 [BOS]，损失不移位', flush=True)
        model.set_loop(LT.LoopConfig(loop_start=4, loop_end=7, loop_L=2, loop_L_max=3))
        clu = None; off = None
        ck = {}                      # 修 bug：从零训时 --loop-l 会用到 ck
        print('[gpu] 从零开始', flush=True)

    if a.token_order:
        cfg.token_order = a.token_order
        model.order = torch.tensor(M.make_token_order(cfg.grid, a.token_order))
        print('[gpu] token_order =', a.token_order, '| order[:8] =', model.order[:8].tolist(), flush=True)
    if a.loop_l and hasattr(model, 'set_loop'):
        _lc = ck.get('loop_cfg') or {}
        model.set_loop(LT.LoopConfig(
            loop_start=_lc.get('loop_start', 4), loop_end=_lc.get('loop_end', 7),
            loop_L=a.loop_l, loop_L_max=max(a.loop_l, 3),
            step_enc=_lc.get('step_enc', True), cross_res=_lc.get('cross_res', True),
            loop_random=bool(getattr(a, 'loop_random', 0)),
            step_init_scale=float(getattr(a, 'loop_step_scale', 0.0)),
            gate_init_bias=float(getattr(a, 'loop_gate_bias', -4.0))))
        print('[gpu] loop_L 覆盖为', a.loop_l, '｜ random =', bool(getattr(a, 'loop_random', 0)), flush=True)
    elif getattr(a, 'loop_random', 0) and hasattr(model, 'set_loop'):
        _lc = ck.get('loop_cfg') or {}
        model.set_loop(LT.LoopConfig(
            loop_start=_lc.get('loop_start', 4), loop_end=_lc.get('loop_end', 7),
            loop_L=_lc.get('loop_L', 2), loop_L_max=max(_lc.get('loop_L_max', 3), 3),
            step_enc=_lc.get('step_enc', True), cross_res=_lc.get('cross_res', True),
            loop_random=True,
            step_init_scale=float(getattr(a, 'loop_step_scale', 0.0)),
            gate_init_bias=float(getattr(a, 'loop_gate_bias', -4.0))))
        print('[gpu] 开启随机循环轮数 random=L~U{1..L_max}', flush=True)
    model.to(dev)
    V = cfg.vocab_size
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, betas=(0.9, 0.95), weight_decay=0.01)
    use_amp = a.amp > 0 and dev == 'cuda'
    amp_dtype = torch.bfloat16 if a.amp == 2 else torch.float16
    scaler = torch.amp.GradScaler('cuda', enabled=(use_amp and a.amp == 1))

    use_bos = bool(getattr(cfg, 'use_bos', False))
    def _ce(lg, tgt):
        if isinstance(lg, (tuple, list)):          # 因子化头
            cl, cd = lg
            cid = clu[tgt]; oid = off[tgt]
            return (F.cross_entropy(cl.reshape(-1, cl.shape[-1]), cid.reshape(-1))
                    + F.cross_entropy(cd.reshape(-1, cd.shape[-1]), oid.reshape(-1)))
        return F.cross_entropy(lg.reshape(-1, lg.shape[-1]), tgt.reshape(-1))

    def _cut(lg):
        # 切【时间轴】（dim=1），保留 batch
        if isinstance(lg, (tuple, list)):
            return tuple(t[:, :-1] for t in lg)
        return lg[:, :-1]

    def _onehot_cond(cond):
        if cond is None:
            return None
        return torch.nn.functional.one_hot(cond, cfg.vocab_size).float()

    def ce(batch, cond=None):
        with torch.autocast(device_type=dev, dtype=amp_dtype, enabled=use_amp):
            lg = model.forward_logits(batch, _onehot_cond(cond))[1][0]
            if use_bos:
                return _ce(lg, batch)
            if getattr(a, 'cond_len', 0):
                # 条件训练（分层第二级）：前 K 个是已知的条件 token，损失只算在后面的目标段
                K = int(a.cond_len)
                return _ce(_cut(lg)[:, K - 1:, :], batch[:, K:])
            return _ce(_cut(lg), batch[:, 1:])

    @torch.no_grad()
    def val_ce():
        model.eval(); tot = 0.0; n = 0
        vs = max(1, a.bs // 2)
        for i in range(0, va.shape[0], vs):
            b = va[i:i + vs].to(dev)
            cd = cva[i:i + vs].to(dev) if cva is not None else None
            with torch.autocast(device_type=dev, dtype=amp_dtype, enabled=use_amp):
                lg = model.forward_logits(b, _onehot_cond(cd))[1][0]
                if getattr(a, 'cond_len', 0):
                    K = int(a.cond_len)
                    l = _ce(_cut(lg)[:, K - 1:, :], b[:, K:])
                else:
                    l = _ce(lg, b) if use_bos else _ce(_cut(lg), b[:, 1:])
            tot += float(l) * b.shape[0]; n += b.shape[0]
        model.train()
        return tot / max(1, n)

    def lr_at(step):
        if step < a.warmup:
            return a.lr * (step + 1) / a.warmup
        prog = (step - a.warmup) / max(1, a.steps - a.warmup)
        return a.lr_min + (a.lr - a.lr_min) * 0.5 * (1 + math.cos(math.pi * prog))

    t0 = time.time()
    model.train()
    for step in range(a.steps):
        opt.zero_grad(set_to_none=True)
        loss_acc = 0.0
        for _mi in range(a.accum):
            idx = torch.randint(0, tr.shape[0], (a.bs,))
            batch = tr[idx].to(dev, non_blocking=True)
            cond = None
            if ctr is not None:
                cond = ctr[idx].to(dev)
            loss_m = ce(batch, cond) / a.accum
            scaler.scale(loss_m).backward()
            loss_acc += float(loss_m)
        loss = loss_acc
        for g in opt.param_groups:
            g['lr'] = lr_at(step)
        if scaler.is_enabled():
            scaler.unscale_(opt)
        gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
        scaler.step(opt)
        scaler.update()

        if (step + 1) % a.log_every == 0:
            rec = {'step': step + 1, 'loss': round(float(loss), 5),
                   'lr': round(lr_at(step), 8), 'gnorm': round(gn, 3),
                   'sec': round(time.time() - t0, 1)}
            print('[gpu] %s' % json.dumps(rec), flush=True)
            logf.write(json.dumps(rec) + '\n'); logf.flush()

        if (step + 1) % a.ckpt_every == 0:
            v = val_ce()
            print('[gpu] VAL step=%d ce=%.5f' % (step + 1, v), flush=True)
            logf.write(json.dumps({'step': step + 1, 'val_ce': round(v, 5)}) + '\n'); logf.flush()
            torch.save({'model': model.state_dict(), 'step': step + 1, 'cfg': cfg.__dict__,
                        'loop_cfg': getattr(model, 'loop_cfg', {}).__dict__ if hasattr(model, 'loop_cfg') else None},
                       os.path.join(a.out, 'ckpt_%d.pt' % (step + 1)))

    torch.save({'model': model.state_dict(), 'step': a.steps, 'cfg': cfg.__dict__,
                'loop_cfg': getattr(model, 'loop_cfg', {}).__dict__ if hasattr(model, 'loop_cfg') else None},
               os.path.join(a.out, 'ckpt_last.pt'))
    print('[gpu] done %d 步 用时 %.1f 分钟' % (a.steps, (time.time() - t0) / 60), flush=True)
    logf.close()


if __name__ == '__main__':
    main()
