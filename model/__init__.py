"""Decoder-only transformer (pipeline Part 5): RoPE, RMSNorm, SwiGLU,
tied embeddings, no bias, no dropout. GPU-only: refuses CPU."""
from model.model import PicoMath, count_params, build_model, require_cuda

__all__ = ["PicoMath", "count_params", "build_model", "require_cuda"]
