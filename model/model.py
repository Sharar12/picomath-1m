"""Model A (plain) and Model B (looped/weight-shared) per pipeline Part 5.

Parameter counts are exact spec values:
  A: d128 L5 H4 ff344           ->   994,688
  B: d160 L3(unique) x3 loops H5 ff432 -> 937,280
The program stops if trainable parameters exceed 1,000,000.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


_VRAM_CAPPED = False


def require_cuda(max_vram_gb: float = 10.0, cpu_threads: int = 15) -> torch.device:
    """GPU-only guard + VRAM cap: this process may use at most `max_vram_gb`
    of GPU memory (default 10 GB), preventing whole-GPU OOM crashes.
    CPU work (data generation, small torch ops) is capped at `cpu_threads`."""
    global _VRAM_CAPPED
    if not torch.cuda.is_available():
        raise SystemExit("GPU-only project: CUDA is not available. "
                         "Refusing to run on CPU.")
    if not _VRAM_CAPPED:
        import os
        os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "max_split_size_mb:128")
        total = torch.cuda.get_device_properties(0).total_memory
        frac = min(1.0, (max_vram_gb * 1024 ** 3) / total)
        torch.cuda.set_per_process_memory_fraction(frac, 0)
        _VRAM_CAPPED = True
    if cpu_threads and cpu_threads > 0:
        torch.set_num_threads(int(cpu_threads))
        try:
            torch.set_num_interop_threads(int(cpu_threads))
        except RuntimeError:
            pass  # interop pool already started; intra-op cap above still applies
    return torch.device("cuda")


class RMSNorm(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))

    def forward(self, x):
        var = x.float().pow(2).mean(dim=-1, keepdim=True)
        x = x * torch.rsqrt(var + 1e-6).to(x.dtype)
        return x * self.weight


def build_rope(head_dim: int, max_seq_len: int, device) -> tuple[torch.Tensor, torch.Tensor]:
    freqs = 1.0 / (10000.0 ** (torch.arange(0, head_dim, 2, device=device).float() / head_dim))
    pos = torch.arange(max_seq_len, device=device).float()
    angles = torch.outer(pos, freqs)  # (T, head_dim/2)
    emb = torch.cat([angles, angles], dim=-1)
    return emb.cos(), emb.sin()


def apply_rope(x, cos, sin, position_ids=None):
    # x: (B, H, T, D); cos/sin: (T, D) indexed by position_ids (B, T) if given
    if position_ids is None:
        T = x.shape[2]
        c = cos[None, None, :T, :].to(x.dtype)
        s = sin[None, None, :T, :].to(x.dtype)
    else:
        c = cos[position_ids][:, None, :, :].to(x.dtype)
        s = sin[position_ids][:, None, :, :].to(x.dtype)
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    rotated = torch.cat([-x2, x1], dim=-1)
    return x * c + rotated * s


class Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        d, h, ff = cfg["d_model"], cfg["n_head"], cfg["ff_dim"]
        assert d % h == 0
        self.n_head, self.head_dim = h, d // h
        self.norm1 = RMSNorm(d)
        self.norm2 = RMSNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.attn_out = nn.Linear(d, d, bias=False)
        self.w_gate = nn.Linear(d, ff, bias=False)
        self.w_up = nn.Linear(d, ff, bias=False)
        self.w_down = nn.Linear(ff, d, bias=False)

    def forward(self, x, cos, sin, position_ids=None, attn_mask=None):
        B, T, _ = x.shape
        h = self.norm1(x)
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        q = apply_rope(q, cos, sin, position_ids)
        k = apply_rope(k, cos, sin, position_ids)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, is_causal=attn_mask is None)
        y = y.transpose(1, 2).reshape(B, T, -1)
        x = x + self.attn_out(y)
        h = self.norm2(x)
        x = x + self.w_down(F.silu(self.w_gate(h)) * self.w_up(h))
        return x


class PicoMath(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        self.cfg = dict(cfg)
        d = cfg["d_model"]
        self.embed = nn.Embedding(cfg["vocab_size"], d)
        self.n_layer = int(cfg["n_layer"])
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg["n_layer"]))
        self.n_loop = int(cfg.get("n_loop", 1))
        if self.n_loop > 1:
            self.loop_embed = nn.Embedding(self.n_loop, d)
        self.final_norm = RMSNorm(d)
        self.lm_head = nn.Linear(d, cfg["vocab_size"], bias=False)
        self.lm_head.weight = self.embed.weight  # tied, counted once
        cos, sin = build_rope(d // cfg["n_head"], cfg["max_seq_len"], torch.device("cuda"))
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        self.apply(self._init)
        n = count_params(self)
        limit = int(cfg.get("max_params", 1_000_000))
        if n > limit:
            raise SystemExit(f"trainable parameters {n:,} exceed limit {limit:,}; stopping")
        self.param_count = n

    @staticmethod
    def _init(m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, std=0.02)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, std=0.02)

    def forward(self, idx, position_ids=None, attn_mask=None):
        x = self.embed(idx)
        T = idx.shape[1]
        for loop in range(self.n_loop):
            if self.n_loop > 1:
                x = x + self.loop_embed.weight[loop][None, None, :]
            for blk in self.blocks:
                x = blk(x, self.rope_cos, self.rope_sin, position_ids, attn_mask)
        return self.lm_head(self.final_norm(x))

    def num_passes(self) -> int:
        return self.n_layer * self.n_loop


def count_params(model: nn.Module) -> int:
    seen, total = set(), 0
    for p in model.parameters():
        if id(p) not in seen:
            seen.add(id(p))
            total += p.numel()
    return total


def build_model(cfg: dict, device=None) -> PicoMath:
    device = device or require_cuda()
    model = PicoMath(cfg).to(device)
    return model
