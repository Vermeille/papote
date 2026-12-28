import base64
import gzip
import json
import math
import os
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from papote.paths import resolve_asset

DEFAULT_BPE_PATH = Path("benchmarks/assets/general_16k_bpe.json")
SAFETENSORS_FORMAT_VERSION = "papote-safetensors-v1"


def constant_init(module, val: float = 0.0):
    """Initialize module weights to a constant (and zero bias if present)."""
    nn.init.constant_(module.weight, val)
    if getattr(module, "bias", None) is not None:
        nn.init.zeros_(module.bias)
    return module


def xavier_init(module):
    """Initialize module weights with Xavier normal (and zero bias if present)."""
    nn.init.xavier_normal_(module.weight)
    if getattr(module, "bias", None) is not None:
        nn.init.zeros_(module.bias)
    return module


def fan_in_init(module, variance_scale=1.0):
    """Initialize weights uniformly with variance ``variance_scale / fan_in``."""
    fan_in = module.weight[0].numel()
    bound = math.sqrt(3 * variance_scale / fan_in)
    nn.init.uniform_(module.weight, -bound, bound)
    if getattr(module, "bias", None) is not None:
        nn.init.zeros_(module.bias)
    return module


class RMSNorm(nn.RMSNorm):
    """RMSNorm that preserves input dtype (e.g. bf16 under autocast) without FP32 promotion."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.weight.to(x.dtype) if self.weight is not None else None
        return F.rms_norm(x, self.normalized_shape, w, self.eps)


class Canon(nn.Conv1d):
    """Causal depthwise local convolution (identity-initialized, compile-friendly)."""

    def __init__(self, dim, kernel_size=5):
        super().__init__(dim, dim, kernel_size, groups=dim, bias=False)
        self.kernel_size = kernel_size
        with torch.no_grad():
            self.weight.zero_()
            self.weight[:, :, -1] = 1

    def forward(self, x, state: torch.Tensor | None = None):
        # Single-pad causal depthwise conv (exact match to Conv1d, fuses cleanly under compile)
        w = self.weight.squeeze(1).to(x.dtype)  # [D, K]
        k_size = self.kernel_size
        seq_len = x.shape[1]
        if k_size <= 1:
            return x * w[:, -1]
        if state is None:
            xp = F.pad(x, (0, 0, k_size - 1, 0))
        else:
            st = state if state.dtype == x.dtype else state.to(x.dtype)
            xp = torch.cat([st, x], dim=1)
            state.copy_(xp[:, -(k_size - 1) :].detach())
            if seq_len == 1:
                return (xp * w.transpose(0, 1).unsqueeze(0)).sum(dim=1, keepdim=True)
        out = xp[:, k_size - 1 : k_size - 1 + seq_len] * w[:, k_size - 1]
        for k in range(1, k_size):
            out = out + xp[:, k_size - 1 - k : k_size - 1 - k + seq_len] * w[:, k_size - 1 - k]
        return out


class _LayerKVCache:
    """Lightweight per-layer view passed through ``SelfAttention.forward(..., kv_cache=...)``."""

    __slots__ = ("cache", "layer_idx", "attn_mask", "is_causal")

    def __init__(
        self,
        cache: "KVCache",
        layer_idx: int,
        attn_mask: torch.Tensor | None,
        is_causal: bool,
    ):
        self.cache = cache
        self.layer_idx = layer_idx
        self.attn_mask = attn_mask
        self.is_causal = is_causal

    def update_kv(
        self, k: torch.Tensor, v: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, bool]:
        c = self.cache
        li = self.layer_idx
        past = c.seq_len
        t_new = k.shape[2]
        new_len = past + t_new
        if new_len > c.max_seq_len:
            raise ValueError(
                f"KVCache overflow: {new_len} > max_seq_len={c.max_seq_len}. "
                "Call cache.reset() before starting a new window."
            )
        k_buf = c.k[li]
        v_buf = c.v[li]
        if (
            k_buf is None
            or k_buf.shape[0] != k.shape[0]
            or k_buf.device != k.device
            or k_buf.dtype != (c.dtype or k.dtype)
        ):
            eff_dtype = c.dtype or k.dtype
            k_buf = torch.empty(
                (k.shape[0], k.shape[1], c.max_seq_len, k.shape[3]),
                dtype=eff_dtype,
                device=k.device,
            )
            v_buf = torch.empty(
                (v.shape[0], v.shape[1], c.max_seq_len, v.shape[3]),
                dtype=eff_dtype,
                device=v.device,
            )
            c.k[li] = k_buf
            c.v[li] = v_buf
        if k.dtype == k_buf.dtype:
            k_buf[:, :, past:new_len, :] = k
            v_buf[:, :, past:new_len, :] = v
        else:
            k_buf[:, :, past:new_len, :] = k.to(k_buf.dtype)
            v_buf[:, :, past:new_len, :] = v.to(v_buf.dtype)
        k_all = k_buf[:, :, :new_len, :]
        v_all = v_buf[:, :, :new_len, :]
        if k_all.dtype != k.dtype:
            k_all = k_all.to(k.dtype)
            v_all = v_all.to(v.dtype)
        return k_all, v_all, self.attn_mask, self.is_causal


class KVCache:
    """Centralized pre-allocated KV + Canon causal-conv cache for exact O(T) decoding.

    Caches post-RoPE, post-``k_norm`` keys/values alongside each layer's ``canon_a``
    and ``canon_c`` ``(k - 1)``-token history buffers so prefill + incremental decode
    matches a full un-cached forward pass to floating-point precision.

    Supports:
      - Unpadded batch_size>=1 prefill, 1-token decode, and multi-token chunk continuation
      - Variable-length left-padded batches (e.g. parallel RL rollouts) via ``attention_mask``
      - Sliding-window / prefix-safe single-stream stepping via ``step_window(model, ids)``
    """

    def __init__(
        self,
        *,
        num_layers: int,
        batch_size: int = 1,
        max_seq_len: int = 512,
        canon_a_kernels: list[int] | None = None,
        canon_c_kernels: list[int] | None = None,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ):
        self.num_layers = int(num_layers)
        self.batch_size = int(batch_size)
        self.max_seq_len = int(max_seq_len)
        self.canon_a_kernels = list(canon_a_kernels) if canon_a_kernels is not None else [4] * self.num_layers
        self.canon_c_kernels = list(canon_c_kernels) if canon_c_kernels is not None else [4] * self.num_layers
        self.device = torch.device(device) if device is not None else None
        self.dtype = dtype

        self.seq_len: int = 0
        self.k: list[torch.Tensor | None] = [None] * self.num_layers
        self.v: list[torch.Tensor | None] = [None] * self.num_layers
        self.canon_a: list[torch.Tensor | None] = [None] * self.num_layers
        self.canon_c: list[torch.Tensor | None] = [None] * self.num_layers
        self.pad_mask: torch.Tensor | None = None
        self.row_positions: torch.Tensor | None = None
        self._cached_tokens: list[int] | None = None

    def reset(self) -> None:
        """Reset cursor and Canon conv states in place (reusing allocated K/V buffers)."""
        self.seq_len = 0
        self.pad_mask = None
        self.row_positions = None
        self._cached_tokens = None
        for i in range(self.num_layers):
            if self.canon_a[i] is not None:
                self.canon_a[i].zero_()
            if self.canon_c[i] is not None:
                self.canon_c[i].zero_()

    def get_canon_state(self, layer_idx: int, which: str, x: torch.Tensor) -> torch.Tensor | None:
        k_size = self.canon_a_kernels[layer_idx] if which == "a" else self.canon_c_kernels[layer_idx]
        if k_size <= 1:
            return None
        bufs = self.canon_a if which == "a" else self.canon_c
        st = bufs[layer_idx]
        if (
            st is None
            or st.shape[0] != x.shape[0]
            or st.shape[2] != x.shape[2]
            or st.device != x.device
        ):
            st = torch.zeros((x.shape[0], k_size - 1, x.shape[2]), dtype=x.dtype, device=x.device)
            bufs[layer_idx] = st
        elif self.seq_len == 0:
            st.zero_()
        return st

    def layer(
        self, layer_idx: int, attn_mask: torch.Tensor | None, is_causal: bool
    ) -> _LayerKVCache:
        return _LayerKVCache(self, layer_idx, attn_mask, is_causal)

    def mark_cached_tokens(self, tokens: list[int]) -> None:
        """Record the exact token window currently stored in a batch-1 cache."""
        self._cached_tokens = list(tokens)

    @torch.no_grad()
    def step_window(
        self,
        model: "Transformer",
        window_ids: list[int],
        *,
        last_only: bool = True,
    ) -> torch.Tensor:
        """Advance a batch-1 cache over ``window_ids``, automatically handling prefix reuse or window rollover."""
        if not window_ids:
            raise ValueError("window_ids must be non-empty")
        win = list(window_ids[-self.max_seq_len :])
        dev = self.device if self.device is not None else next(model.parameters()).device

        cached = self._cached_tokens
        if (
            cached is not None
            and 0 < len(cached) < len(win)
            and self.seq_len == len(cached)
            and len(win) <= self.max_seq_len
            and win[: len(cached)] == cached
        ):
            suffix = win[len(cached) :]
            x = torch.tensor([suffix], dtype=torch.long, device=dev)
            out = model(x, kv_cache=self, last_only=last_only)
            cached.extend(suffix)
            return out

        self.reset()
        x = torch.tensor([win], dtype=torch.long, device=dev)
        out = model(x, kv_cache=self, last_only=last_only)
        self._cached_tokens = list(win)
        return out


class SquaredReLU(nn.Module):
    def __init__(self, inplace=False):
        super().__init__()
        self.inplace = inplace

    def forward(self, x):
        return F.relu(x, self.inplace).square()


class ZeroScale(nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = nn.Parameter(torch.zeros(1) + 1e-5)

    def forward(self, x):
        return x * self.scale


class SinusoidalPositional(torch.nn.Module):
    """Sinusoidal positional encoding."""

    def __init__(self, embedding_dim, max_seq_length=5000):
        super().__init__()
        pe = torch.zeros(max_seq_length, embedding_dim)
        position = torch.arange(0, max_seq_length, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, embedding_dim, 2).float()
            * (-math.log(10000.0) / embedding_dim)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)

    def forward(self, input_ids):
        return self.pe[:, : input_ids.shape[1], :]


class Rotary(torch.nn.Module):
    _cache = {}

    def __init__(self, dim, base=10000, max_seq_len=None):
        super().__init__()
        self.dim = dim
        self.base = float(base)
        self.max_seq_len = int(max_seq_len) if max_seq_len is not None and max_seq_len > 0 else None
        inv_freq = self._compute_inv_freq(self.dim, self.base)
        self.register_buffer("inv_freq", inv_freq)
        self.register_buffer("cos_cached", None, persistent=False)
        self.register_buffer("sin_cached", None, persistent=False)
        self.register_buffer("cos_cached_bf16", None, persistent=False)
        self.register_buffer("sin_cached_bf16", None, persistent=False)
        self._rebuild_cache(self.max_seq_len)
        self.register_load_state_dict_post_hook(self._on_load_state_dict)

    @staticmethod
    def _compute_inv_freq(dim: int, base: float, device=None, dtype=torch.float32) -> torch.Tensor:
        return 1.0 / (float(base) ** (torch.arange(0, dim, 2, device=device, dtype=dtype) / dim))

    def _rebuild_cache(self, max_seq_len: int | None):
        if max_seq_len is not None and max_seq_len > 0:
            self.max_seq_len = int(max_seq_len)
            # Always compute position angles in FP32 so positions > 256 never quantize in BF16.
            t = torch.arange(self.max_seq_len, device=self.inv_freq.device, dtype=torch.float32)
            freqs = torch.einsum("i,j->ij", t, self.inv_freq.float())
            emb = torch.cat((freqs, freqs), dim=-1)
            self.cos_cached = emb.cos()
            self.sin_cached = emb.sin()
            self.cos_cached_bf16 = self.cos_cached.to(torch.bfloat16)
            self.sin_cached_bf16 = self.sin_cached.to(torch.bfloat16)
        else:
            self.max_seq_len = None
            self.cos_cached = None
            self.sin_cached = None
            self.cos_cached_bf16 = None
            self.sin_cached_bf16 = None

    def _sync_base_from_inv_freq(self):
        if self.inv_freq.numel() >= 2:
            f1 = float(self.inv_freq[1].item())
            if f1 > 0.0:
                self.base = float(round(f1 ** (-self.dim / 2.0), 4))

    def configure_context(self, max_seq_len: int | None = None, base: float | None = None):
        """Update RoPE base (ABF) and/or preallocated sequence cache length in place."""
        if base is not None:
            if float(base) <= 0:
                raise ValueError(f"Expected rope_base > 0, got {base!r}")
            self.base = float(base)
            new_inv = self._compute_inv_freq(
                self.dim, self.base, device=self.inv_freq.device, dtype=self.inv_freq.dtype
            )
            self.inv_freq.copy_(new_inv)
        else:
            self._sync_base_from_inv_freq()
        target_len = self.max_seq_len if max_seq_len is None else int(max_seq_len)
        self._rebuild_cache(target_len)
        self._cache.clear()

    @staticmethod
    def _on_load_state_dict(module, _incompatible_keys):
        module._sync_base_from_inv_freq()
        module._rebuild_cache(module.max_seq_len)
        module._cache.clear()

    def _cache_key(self, device):
        return (self.dim, self.base, device)

    def forward(self, q, k, v, positions=None, seq_dim=-2):
        seq_len = q.shape[seq_dim]
        device = q.device
        use_bf16_cache = (
            q.dtype == torch.bfloat16
            and k.dtype == torch.bfloat16
            and self.cos_cached_bf16 is not None
        )
        # Fast zero-sync integer offset path (used by KVCache unpadded decode!)
        if isinstance(positions, int):
            end_pos = positions + seq_len
            if self.cos_cached is not None and end_pos <= self.cos_cached.shape[0]:
                cos_cached, sin_cached = (
                    (self.cos_cached_bf16, self.sin_cached_bf16)
                    if use_bf16_cache
                    else (self.cos_cached, self.sin_cached)
                )
            else:
                key = self._cache_key(device)
                cos_cached, sin_cached, cached_len = self._cache.get(key, (None, None, 0))
                if cached_len < end_pos or cos_cached is None:
                    t = torch.arange(end_pos, device=device).type_as(self.inv_freq)
                    freqs = torch.einsum("i,j->ij", t, self.inv_freq)
                    emb = torch.cat((freqs, freqs), dim=-1).to(device)
                    cos_cached = emb.cos()
                    sin_cached = emb.sin()
                    self._cache[key] = (cos_cached, sin_cached, end_pos)
            cos, sin = cos_cached[positions:end_pos], sin_cached[positions:end_pos]
            ndim = q.ndim
            seq_dim = seq_dim % ndim
            if seq_dim != ndim - 2:
                shape = [1] * ndim
                shape[seq_dim] = seq_len
                shape[-1] = cos.shape[-1]
                cos = cos.reshape(shape)
                sin = sin.reshape(shape)
            return self.apply_rotary_pos_emb(q, k, v, cos, sin)

        # Optional `(positions_tensor, max_pos_int)` tuple avoids GPU->CPU `.max()` sync!
        pos_max_hint: int | None = None
        if isinstance(positions, tuple):
            positions, pos_max_hint = positions

        if (
            self.cos_cached is not None
            and positions is None
            and seq_len <= self.cos_cached.shape[0]
        ):
            cos_cached, sin_cached = (
                (self.cos_cached_bf16, self.sin_cached_bf16)
                if use_bf16_cache
                else (self.cos_cached, self.sin_cached)
            )
        elif (
            self.cos_cached is not None
            and positions is not None
            and (
                (pos_max_hint is not None and pos_max_hint + 1 <= self.cos_cached.shape[0])
                or (pos_max_hint is None and int(positions.max()) + 1 <= self.cos_cached.shape[0])
            )
        ):
            cos_cached, sin_cached = (
                (self.cos_cached_bf16, self.sin_cached_bf16)
                if use_bf16_cache
                else (self.cos_cached, self.sin_cached)
            )
        else:
            key = self._cache_key(device)
            cos_cached, sin_cached, cached_len = self._cache.get(key, (None, None, 0))
            needed_len = (
                seq_len
                if positions is None
                else ((pos_max_hint + 1) if pos_max_hint is not None else int(positions.max()) + 1)
            )
            if cached_len < needed_len or cos_cached is None:
                t = torch.arange(needed_len, device=device).type_as(self.inv_freq)
                freqs = torch.einsum("i,j->ij", t, self.inv_freq)
                emb = torch.cat((freqs, freqs), dim=-1).to(device)
                cos_cached = emb.cos()
                sin_cached = emb.sin()
                cached_len = needed_len
                self._cache[key] = (cos_cached, sin_cached, cached_len)
        if positions is None:
            cos, sin = cos_cached[:seq_len], sin_cached[:seq_len]
            ndim = q.ndim
            seq_dim = seq_dim % ndim
            if seq_dim != ndim - 2:
                shape = [1] * ndim
                shape[seq_dim] = seq_len
                shape[-1] = cos.shape[-1]
                cos = cos.reshape(shape)
                sin = sin.reshape(shape)
        else:
            cos = cos_cached.index_select(0, positions.reshape(-1)).view(
                positions.shape + (cos_cached.shape[-1],)
            )
            sin = sin_cached.index_select(0, positions.reshape(-1)).view(
                positions.shape + (sin_cached.shape[-1],)
            )
            ndim = q.ndim
            seq_dim = seq_dim % ndim
            shape = [1] * ndim
            shape[0] = cos.shape[0]
            shape[seq_dim] = cos.shape[1]
            shape[-1] = cos.shape[-1]
            cos = cos.reshape(shape)
            sin = sin.reshape(shape)

        return self.apply_rotary_pos_emb(q, k, v, cos, sin)

    def rotate_half(self, x: torch.Tensor) -> torch.Tensor:
        x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2 :]
        return torch.cat((-x2, x1), dim=x1.ndim - 1)

    def apply_rotary_pos_emb(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ):
        cos_q = cos.to(q.dtype)
        sin_q = sin.to(q.dtype)
        cos_k = cos_q if k.dtype == q.dtype else cos.to(k.dtype)
        sin_k = sin_q if k.dtype == q.dtype else sin.to(k.dtype)
        return (
            (q * cos_q) + (self.rotate_half(q) * sin_q),
            (k * cos_k) + (self.rotate_half(k) * sin_k),
            v,
        )


class NoRotary(nn.Module):
    """Pass attention tensors through when rotary embeddings are disabled."""

    def forward(self, q, k, v, positions=None):
        return q, k, v


class ScaledSinosoidal(SinusoidalPositional):
    """Sinusoidal with learned scaling (see FLASH paper)."""

    def __init__(self, embedding_dim, max_seq_length):
        super().__init__(embedding_dim, max_seq_length)
        self.scale_factor = torch.nn.Parameter(torch.tensor([1.0 / embedding_dim**0.5]))

    def forward(self, input_ids):
        return self.scale_factor * self.pe[:, : input_ids.shape[1], :]


class SelfAttention(nn.Module):
    """Causal multi-head / GQA self-attention with optional Qwen gate, Santa posterior gate,
    K-only L2 normalization, and zero-initialized query projection.

    Canonical Santa attention:
      - `gate_mode="elementwise"`: Qwen input-dependent sigmoid gate `sigmoid(g)` fused in `qkv`.
      - `post_gate="feat64"`, `post_gate_mul=True`, `post_gate_act="sigmoid"`, `post_gate_norm=False`:
        per-head posterior gate `sigmoid(att @ W_go + b_go)` multiplying `att * sigmoid(g)`.
      - `k_norm=True`: L2-normalizes keys per head in FP32 after RoPE (`k_hat = k / ||k||_2`,
        leaving `q` unnormalized as dynamic per-query inverse temperature) with `scale=1.0`,
        100% compatible with native Flash/cuDNN SDPA.
      - `zero_q_init=True`: zero-initializes the query projection slice of `qkv` (`W_q=0, b_q=0`)
        so every head starts at exact uniform causal attention (`1/(i+1)`) and anneals sharpness
        smoothly as `||q||_2` grows.
      - Optional `v_head_size` (asymmetric V width) and `num_kv_heads` (GQA/MQA via `enable_gqa`).
    """

    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        head_size: int,
        rotary: bool = True,
        bf16_sdpa: bool = True,
        max_seq_len: int | None = None,
        rope_base: float = 10000.0,
        gate_mode: str = "elementwise",
        post_gate: str = "none",
        post_gate_mul: bool = True,
        post_gate_norm: bool = False,
        post_gate_act: str = "sigmoid",
        v_head_size: int | None = None,
        num_kv_heads: int | None = None,
        k_norm: bool = False,
        zero_q_init: bool = False,
    ):
        super().__init__()
        self.num_heads = int(num_heads)
        self.num_kv_heads = self.num_heads if num_kv_heads is None else int(num_kv_heads)
        if self.num_kv_heads <= 0 or self.num_heads % self.num_kv_heads != 0:
            raise ValueError(
                f"num_heads ({self.num_heads}) must be divisible by num_kv_heads ({self.num_kv_heads})"
            )
        self.head_size = int(head_size)
        self.v_head_size = self.head_size if v_head_size is None else int(v_head_size)
        self.bf16_sdpa = bool(bf16_sdpa)
        self.k_norm = bool(k_norm)
        self.zero_q_init = bool(zero_q_init)
        self.gate_mode = str(gate_mode)
        if self.gate_mode not in ("elementwise", "none"):
            raise ValueError(f"Unknown gate_mode {self.gate_mode!r}; expected 'elementwise' or 'none'")
        self.post_gate = str(post_gate)
        if self.post_gate not in ("none", "feat64"):
            raise ValueError(f"Unknown post_gate {self.post_gate!r}; expected 'none' or 'feat64'")
        self.post_gate_mul = bool(post_gate_mul)
        self.post_gate_norm = bool(post_gate_norm)
        self.post_gate_act = str(post_gate_act)
        if self.post_gate_act != "sigmoid":
            raise ValueError(f"Unknown post_gate_act {self.post_gate_act!r}; expected 'sigmoid'")

        inner_q = self.head_size * self.num_heads
        inner_k = self.head_size * self.num_kv_heads
        inner_v_kv = self.v_head_size * self.num_kv_heads
        inner_v = self.v_head_size * self.num_heads

        qkv_out = inner_q + inner_k + inner_v_kv + (inner_v if self.gate_mode == "elementwise" else 0)
        self.qkv = fan_in_init(nn.Linear(hidden_size, qkv_out))
        if self.zero_q_init:
            with torch.no_grad():
                self.qkv.weight[:inner_q].zero_()
                if self.qkv.bias is not None:
                    self.qkv.bias[:inner_q].zero_()

        if self.post_gate == "feat64":
            # 3D (h, dv, dv) -> AdamW decay (wd=0.1); zero-init makes post_gate a smooth no-op at step 0.
            self.w_go = nn.Parameter(torch.zeros(self.num_heads, self.v_head_size, self.v_head_size))
            self.b_go = (
                nn.Parameter(torch.full((self.num_heads * self.v_head_size,), 1.5))
                if self.post_gate_mul
                else None
            )
        else:
            self.w_go = None
            self.b_go = None

        self.fc = constant_init(nn.Linear(inner_v, hidden_size, bias=False), 0)
        self.rotary = (
            Rotary(self.head_size, base=rope_base, max_seq_len=max_seq_len)
            if rotary
            else NoRotary()
        )

    def forward(self, x, kv_cache=None, positions=None):
        b, l = x.shape[0], x.shape[1]
        h, h_kv, d, dv = self.num_heads, self.num_kv_heads, self.head_size, self.v_head_size

        if self.gate_mode == "none":
            if d == dv and h_kv == h:
                q, k, v = self.qkv(x).reshape(b, l, 3, h, d).permute(2, 0, 3, 1, 4)
            else:
                q, k, v = self.qkv(x).split([h * d, h_kv * d, h_kv * dv], dim=-1)
                q = q.reshape(b, l, h, d).permute(0, 2, 1, 3)
                k = k.reshape(b, l, h_kv, d).permute(0, 2, 1, 3)
                v = v.reshape(b, l, h_kv, dv).permute(0, 2, 1, 3)
            g = None
        else:
            if d == dv and h_kv == h:
                q, k, v, g = self.qkv(x).reshape(b, l, 4, h, d).permute(2, 0, 3, 1, 4)
            else:
                q, k, v, g = self.qkv(x).split([h * d, h_kv * d, h_kv * dv, h * dv], dim=-1)
                q = q.reshape(b, l, h, d).permute(0, 2, 1, 3)
                k = k.reshape(b, l, h_kv, d).permute(0, 2, 1, 3)
                v = v.reshape(b, l, h_kv, dv).permute(0, 2, 1, 3)
                g = g.reshape(b, l, h, dv).permute(0, 2, 1, 3)

        if isinstance(kv_cache, _LayerKVCache):
            q, k, v = self.rotary(q, k, v, positions=positions)
            sdpa_scale = None
            if self.k_norm:
                k = F.normalize(k.float(), dim=-1, eps=1e-6).to(q.dtype)
                sdpa_scale = 1.0
            k, v, attn_mask, is_causal = kv_cache.update_kv(k, v)
        else:
            if kv_cache is not None:
                k = torch.cat([kv_cache[0], k], dim=2)
                v = torch.cat([kv_cache[1], v], dim=2)
                kv_cache[:] = [k, v]

            q, k, v = self.rotary(q, k, v, positions=positions)

            sdpa_scale = None
            if self.k_norm:
                k = F.normalize(k.float(), dim=-1, eps=1e-6).to(q.dtype)
                sdpa_scale = 1.0
            attn_mask = None
            is_causal = kv_cache is None

        if self.bf16_sdpa:
            att = F.scaled_dot_product_attention(
                q,
                k,
                v,
                attn_mask=attn_mask,
                is_causal=is_causal,
                scale=sdpa_scale,
                enable_gqa=(h_kv != h),
            ).to(x.dtype)
        else:
            att = F.scaled_dot_product_attention(
                q.float(),
                k.float(),
                v.float(),
                attn_mask=attn_mask,
                is_causal=is_causal,
                scale=sdpa_scale,
                enable_gqa=(h_kv != h),
            ).to(x.dtype)

        if self.post_gate == "feat64":
            att_in = (
                F.rms_norm(att.float(), (dv,), eps=1e-6).to(att.dtype)
                if self.post_gate_norm
                else att
            )
            post = torch.einsum("bhld,hde->bhle", att_in, self.w_go.to(att.dtype))
            if self.post_gate_mul:
                p_gate = torch.sigmoid(post + self.b_go.view(1, h, 1, dv).to(att.dtype))
                att = (att * torch.sigmoid(g) * p_gate) if g is not None else (att * p_gate)
            else:
                att = att * torch.sigmoid(g + post if g is not None else post)
        elif g is not None:
            att = att * torch.sigmoid(g)

        gated = att.permute(0, 2, 1, 3).contiguous().reshape(b, l, h * dv)
        return self.fc(gated)


class MultiQuerySelfAttention(nn.Module):
    def __init__(self, hidden_size, num_heads, head_size):
        super().__init__()
        self.num_heads = num_heads
        self.head_size = head_size
        self.qkv = xavier_init(
            nn.Linear(hidden_size, head_size * num_heads + 2 * head_size, bias=False)
        )
        self.norm = nn.LayerNorm(self.qkv.out_features)
        self.fc = constant_init(
            nn.Linear(head_size * num_heads, hidden_size, bias=False), 0
        )

    def forward(self, x, kv_cache=None):
        b, l, h, d = x.shape[0], x.shape[1], self.num_heads, self.head_size
        qkv = self.norm(self.qkv(x)).reshape(b, l, -1, d).permute(2, 0, 1, 3)
        q, k, v = (
            qkv[2:].transpose(0, 1),
            qkv[0:1].transpose(0, 1),
            qkv[1:2].transpose(0, 1),
        )
        if kv_cache is not None:
            k = torch.cat([kv_cache[0], k], dim=2)
            v = torch.cat([kv_cache[1], v], dim=2)
            kv_cache[:] = [k, v]
        att = F.scaled_dot_product_attention(q, k, v, is_causal=kv_cache is None)
        att = att.permute(0, 2, 1, 3).contiguous().reshape(b, l, h * d)
        return self.fc(att)


class GEGLU(nn.Module):
    def forward(self, x):
        x, gate = x.chunk(2, dim=-1)
        return x * F.gelu(gate)


def default_swiglu_dim(hidden_size: int) -> int:
    """Standard (8/3) * d SwiGLU hidden width (8*d^2 params), rounded to a tensor-core friendly multiple."""
    raw = (8 * hidden_size) // 3
    mult = 64 if hidden_size >= 64 else 8
    return max(mult, ((raw + mult // 2) // mult) * mult)


class SwiGLU(nn.Module):
    def forward(self, x):
        x, gate = x.chunk(2, dim=-1)
        return x * F.silu(gate)


class TransformerBlock(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        head_size: int,
        rotary: bool = True,
        bf16_sdpa: bool = True,
        max_seq_len: int | None = None,
        rope_base: float = 10000.0,
        mlp_dim: int | None = None,
        gate_mode: str = "elementwise",
        post_gate: str = "none",
        post_gate_mul: bool = True,
        post_gate_norm: bool = False,
        post_gate_act: str = "sigmoid",
        v_head_size: int | None = None,
        num_kv_heads: int | None = None,
        k_norm: bool = False,
        zero_q_init: bool = False,
    ):
        super().__init__()
        eff_mlp_dim = default_swiglu_dim(hidden_size) if mlp_dim is None else int(mlp_dim)
        self.layer_norm1 = RMSNorm(hidden_size, elementwise_affine=True)
        self.sa = SelfAttention(
            hidden_size,
            num_heads,
            head_size,
            rotary=rotary,
            bf16_sdpa=bf16_sdpa,
            max_seq_len=max_seq_len,
            rope_base=rope_base,
            gate_mode=gate_mode,
            post_gate=post_gate,
            post_gate_mul=post_gate_mul,
            post_gate_norm=post_gate_norm,
            post_gate_act=post_gate_act,
            v_head_size=v_head_size,
            num_kv_heads=num_kv_heads,
            k_norm=k_norm,
            zero_q_init=zero_q_init,
        )
        self.canon_a = Canon(hidden_size, 4)
        self.layer_norm2 = RMSNorm(hidden_size, elementwise_affine=True)
        self.canon_c = Canon(hidden_size, 4)
        self.feed_forward = nn.Sequential(
            fan_in_init(nn.Linear(hidden_size, 2 * eff_mlp_dim)),
            SwiGLU(),
            constant_init(nn.Linear(eff_mlp_dim, hidden_size, bias=False), 0),
        )

    def forward(self, x, kv_cache=None, positions=None, *, valid_mask: torch.Tensor | None = None):
        if isinstance(kv_cache, _LayerKVCache):
            h_sa = self.layer_norm1(x)
            ca_st = kv_cache.cache.get_canon_state(kv_cache.layer_idx, "a", h_sa)
            sa_out = self.sa(self.canon_a(h_sa, state=ca_st), kv_cache, positions=positions)
            if valid_mask is not None:
                sa_out = sa_out * valid_mask
            x = sa_out + x
            h_mlp = self.layer_norm2(x)
            cc_st = kv_cache.cache.get_canon_state(kv_cache.layer_idx, "c", h_mlp)
            mlp_out = self.feed_forward(self.canon_c(h_mlp, state=cc_st))
            if valid_mask is not None:
                mlp_out = mlp_out * valid_mask
            return mlp_out + x
        x = self.sa(self.canon_a(self.layer_norm1(x)), kv_cache, positions=positions) + x
        x = self.feed_forward(self.canon_c(self.layer_norm2(x))) + x
        return x


class TokenDict(nn.Module):
    def __init__(self, num_tokens, hidden_size, tied_embedding=False, unembed_init="zero"):
        super().__init__()
        self.num_tokens = num_tokens
        self.hidden_size = hidden_size
        self.token_embedding = fan_in_init(nn.Embedding(num_tokens, hidden_size))
        self.unembed = nn.Linear(hidden_size, num_tokens, bias=True)

        if tied_embedding:
            self.unembed.weight = self.token_embedding.weight
        elif unembed_init == "zero":
            nn.init.zeros_(self.unembed.weight)
            nn.init.zeros_(self.unembed.bias)
        else:
            xavier_init(self.unembed)

    def forward(self, input_ids, latents, embed=True):
        if embed:
            return self.token_embedding(input_ids)
        return self.unembed(latents)


class Pad(nn.Module):
    def __init__(self, pad, value=0):
        super().__init__()
        self.pad = pad
        self.value = value

    def forward(self, x):
        return F.pad(x, self.pad, value=self.value)


class Transformer(nn.Module):
    def __init__(
        self,
        num_tokens: int,
        hidden_size: int,
        num_layers: int,
        num_heads: int,
        head_size: int,
        context_size: int,
        rotary: bool = True,
        bf16_sdpa: bool = True,
        chunked_ce: bool = True,
        unembed_init: str = "zero",
        rope_base: float = 10000.0,
        dense_residual: bool = False,
        mlp_dim: int | None = None,
        gate_mode: str = "elementwise",
        post_gate: str = "none",
        post_gate_mul: bool = True,
        post_gate_norm: bool = False,
        post_gate_act: str = "sigmoid",
        v_head_size: int | None = None,
        num_kv_heads: int | None = None,
        k_norm: bool = False,
        zero_q_init: bool = False,
    ):
        super().__init__()
        self.register_buffer("context_size", torch.tensor(context_size))
        self.register_buffer("rotary_flag", torch.tensor(rotary))
        self.k_norm = bool(k_norm)
        self.zero_q_init = bool(zero_q_init)
        if self.k_norm:
            # Persisted only when enabled so legacy k_norm=False checkpoints stay 100% strict-compatible.
            self.register_buffer("k_norm_flag", torch.tensor(True))
        self.bf16_sdpa = bool(bf16_sdpa)
        self.chunked_ce = bool(chunked_ce)
        self.dense_residual = bool(dense_residual)
        self.gate_mode = str(gate_mode)
        self.post_gate = str(post_gate)
        self.post_gate_mul = bool(post_gate_mul)
        self.post_gate_norm = bool(post_gate_norm)
        self.post_gate_act = str(post_gate_act)
        self.v_head_size = None if v_head_size is None else int(v_head_size)
        self.num_kv_heads = None if num_kv_heads is None else int(num_kv_heads)

        self.token_embedding = TokenDict(
            num_tokens, hidden_size, tied_embedding=False, unembed_init=unembed_init
        )
        self.layer_norm_in = RMSNorm(hidden_size, elementwise_affine=True)
        self.transformer_blocks = nn.ModuleList(
            [
                TransformerBlock(
                    hidden_size,
                    num_heads,
                    head_size,
                    rotary=rotary,
                    bf16_sdpa=bf16_sdpa,
                    max_seq_len=context_size,
                    rope_base=rope_base,
                    mlp_dim=mlp_dim,
                    gate_mode=self.gate_mode,
                    post_gate=self.post_gate,
                    post_gate_mul=self.post_gate_mul,
                    post_gate_norm=self.post_gate_norm,
                    post_gate_act=self.post_gate_act,
                    v_head_size=self.v_head_size,
                    num_kv_heads=self.num_kv_heads,
                    k_norm=self.k_norm,
                    zero_q_init=self.zero_q_init,
                )
                for _ in range(num_layers)
            ]
        )
        n_sub = 2 * num_layers
        self.dense_alphas = (
            nn.ParameterList(nn.Parameter(torch.ones(1 + k)) for k in range(n_sub + 1))
            if self.dense_residual
            else None
        )

    def extend_context(self, context_size: int, rope_base: float | None = None):
        """Extend context length and optionally adjust RoPE base frequency (ABF) in place."""
        new_ctx = int(context_size)
        if new_ctx <= 0:
            raise ValueError(f"Expected context_size > 0, got {context_size!r}")
        self.context_size.fill_(new_ctx)
        for mod in self.modules():
            if isinstance(mod, Rotary):
                mod.configure_context(max_seq_len=new_ctx, base=rope_base)

    def make_kv_cache(
        self,
        batch_size: int = 1,
        max_seq_len: int | None = None,
        *,
        dtype: torch.dtype | None = None,
        device: torch.device | str | None = None,
    ) -> KVCache:
        """Create a pre-allocated KV + Canon cache bound to this model's geometry."""
        eff_max = int(max_seq_len) if max_seq_len is not None else int(self.context_size.item())
        eff_dev = torch.device(device) if device is not None else next(self.parameters()).device
        return KVCache(
            num_layers=len(self.transformer_blocks),
            batch_size=int(batch_size),
            max_seq_len=eff_max,
            canon_a_kernels=[int(blk.canon_a.kernel_size) for blk in self.transformer_blocks],
            canon_c_kernels=[int(blk.canon_c.kernel_size) for blk in self.transformer_blocks],
            device=eff_dev,
            dtype=dtype,
        )

    def check_params(self):
        from collections import Counter

        allp = set(self.parameters())
        namedp = {p: n for n, p in self.named_parameters()}
        decays = set(self.decayable_parameters())
        undecays = set(self.undecayable_parameters())
        assert len(decays & undecays) == 0
        assert len(allp - decays - undecays) == 0
        dup_decay = [
            namedp[p]
            for p, cnt in Counter(self.decayable_parameters()).items()
            if cnt > 1
        ]
        assert len(dup_decay) == 0, f"Duplicated decayable parameters: {dup_decay}"
        dup_undecay = [
            namedp[p]
            for p, cnt in Counter(self.undecayable_parameters()).items()
            if cnt > 1
        ]
        assert len(dup_undecay) == 0, f"Duplicated undecayable parameters: {dup_undecay}"

    def forward(
        self,
        input_ids,
        kv_cache=None,
        output_ids=None,
        loss_fn=F.cross_entropy,
        positions=None,
        z_loss: float = 0.0,
        last_only: bool = False,
        attention_mask: torch.Tensor | None = None,
    ):
        use_structured_cache = isinstance(kv_cache, KVCache)
        step_attn_mask = None
        step_is_causal = True
        valid_mask = None
        eff_positions = positions
        seq_t = int(input_ids.shape[1])
        bsz = int(input_ids.shape[0])

        if use_structured_cache:
            past_len = kv_cache.seq_len
            new_len = past_len + seq_t
            if new_len > kv_cache.max_seq_len:
                raise ValueError(
                    f"KVCache overflow: {new_len} > max_seq_len={kv_cache.max_seq_len}. "
                    "Call cache.reset() before starting a new window."
                )
            dev = input_ids.device

            if attention_mask is not None or kv_cache.pad_mask is not None:
                if kv_cache.pad_mask is None or kv_cache.pad_mask.shape[0] != bsz or kv_cache.pad_mask.device != dev:
                    kv_cache.pad_mask = torch.zeros((bsz, kv_cache.max_seq_len), dtype=torch.bool, device=dev)
                if attention_mask is not None:
                    am_cur = attention_mask.bool().to(dev)
                    kv_cache.pad_mask[:, past_len:new_len] = am_cur
                    valid_mask = am_cur.unsqueeze(-1)
                else:
                    am_cur = None
                    kv_cache.pad_mask[:, past_len:new_len] = True

                if eff_positions is None:
                    if past_len == 0:
                        assert am_cur is not None
                        pos_t = (am_cur.long().cumsum(dim=-1) - 1).clamp_min(0)
                        kv_cache.row_positions = am_cur.long().sum(dim=-1)
                        eff_positions = (pos_t, max(0, new_len - 1))
                    else:
                        if kv_cache.row_positions is None:
                            kv_cache.row_positions = kv_cache.pad_mask[:, :past_len].long().sum(dim=-1)
                        if am_cur is None:
                            if seq_t == 1:
                                pos_t = kv_cache.row_positions.unsqueeze(1)
                            else:
                                pos_t = kv_cache.row_positions.unsqueeze(1) + torch.arange(seq_t, device=dev).unsqueeze(0)
                            kv_cache.row_positions = kv_cache.row_positions + seq_t
                        else:
                            inc = am_cur.long().cumsum(dim=-1) - 1
                            pos_t = (kv_cache.row_positions.unsqueeze(1) + inc).clamp_min(0)
                            kv_cache.row_positions = kv_cache.row_positions + am_cur.long().sum(dim=-1)
                        eff_positions = (pos_t, max(0, new_len - 1))

                step_is_causal = False
                if seq_t == 1:
                    step_attn_mask = kv_cache.pad_mask[:, :new_len].view(bsz, 1, 1, new_len)
                else:
                    k_idx = torch.arange(new_len, device=dev).unsqueeze(0)
                    q_idx = (past_len + torch.arange(seq_t, device=dev)).unsqueeze(1)
                    causal = k_idx <= q_idx  # (seq_t, new_len)
                    mask_btk = causal.unsqueeze(0) & kv_cache.pad_mask[:, :new_len].unsqueeze(1)
                    # Guarantee every query row (even left-padded rows) attends to itself to avoid NaN softmax
                    self_cols = past_len + torch.arange(seq_t, device=dev)
                    mask_btk[:, torch.arange(seq_t, device=dev), self_cols] = True
                    step_attn_mask = mask_btk.unsqueeze(1)
            else:
                if eff_positions is None and past_len > 0:
                    eff_positions = past_len
                if seq_t == 1:
                    step_attn_mask = None
                    step_is_causal = False
                elif past_len == 0:
                    step_attn_mask = None
                    step_is_causal = True
                else:
                    k_idx = torch.arange(new_len, device=dev).unsqueeze(0)
                    q_idx = (past_len + torch.arange(seq_t, device=dev)).unsqueeze(1)
                    step_attn_mask = (k_idx <= q_idx).view(1, 1, seq_t, new_len)
                    step_is_causal = False
        elif kv_cache is not None and len(kv_cache) != len(self.transformer_blocks):
            kv_cache.clear()
            kv_cache.extend(
                [
                    [
                        torch.empty(0).to(input_ids.device),
                        torch.empty(0).to(input_ids.device),
                    ]
                    for _ in range(len(self.transformer_blocks))
                ]
            )

        outputs = self.token_embedding(input_ids, latents=None, embed=True)
        if torch.is_autocast_enabled(outputs.device.type):
            outputs = outputs.to(torch.get_autocast_dtype(outputs.device.type))
        outputs = self.layer_norm_in(outputs)
        vmask_t = valid_mask.to(outputs.dtype) if valid_mask is not None else None
        if vmask_t is not None:
            outputs = outputs * vmask_t

        if self.dense_residual:
            if use_structured_cache:
                # Single-matmul dense mixing avoids 300+ tiny eager kernel launches during decode
                n_slots = 1 + 2 * len(self.transformer_blocks)
                d_flat = bsz * seq_t * outputs.shape[-1]
                feats_flat = torch.empty((n_slots, d_flat), dtype=outputs.dtype, device=outputs.device)
                feats_flat[0] = outputs.reshape(-1)

                def mix_cached(alpha, n_cur: int):
                    return torch.matmul(alpha.to(outputs.dtype), feats_flat[:n_cur]).view(
                        bsz, seq_t, outputs.shape[-1]
                    )

                step = 0
                for i, blk in enumerate(self.transformer_blocks):
                    h_sa = blk.layer_norm1(mix_cached(self.dense_alphas[step], step + 1))
                    lcache = kv_cache.layer(i, step_attn_mask, step_is_causal)
                    ca_st = kv_cache.get_canon_state(i, "a", h_sa)
                    sa_out = blk.sa(blk.canon_a(h_sa, state=ca_st), lcache, positions=eff_positions)
                    if vmask_t is not None:
                        sa_out = sa_out * vmask_t
                    step += 1
                    feats_flat[step] = sa_out.reshape(-1)

                    h_mlp = blk.layer_norm2(mix_cached(self.dense_alphas[step], step + 1))
                    cc_st = kv_cache.get_canon_state(i, "c", h_mlp)
                    mlp_out = blk.feed_forward(blk.canon_c(h_mlp, state=cc_st))
                    if vmask_t is not None:
                        mlp_out = mlp_out * vmask_t
                    step += 1
                    feats_flat[step] = mlp_out.reshape(-1)

                outputs = mix_cached(self.dense_alphas[-1], n_slots)
            else:
                feats = [outputs]

                def mix_vec(alpha):
                    a = alpha.to(outputs.dtype)
                    h = a[0] * feats[0]
                    for j in range(1, len(feats)):
                        h = h + a[j] * feats[j]
                    return h

                step = 0
                for i, blk in enumerate(self.transformer_blocks):
                    h_sa = blk.layer_norm1(mix_vec(self.dense_alphas[step]))
                    sa_out = blk.sa(
                        blk.canon_a(h_sa),
                        kv_cache[i] if kv_cache else None,
                        positions=eff_positions,
                    )
                    if vmask_t is not None:
                        sa_out = sa_out * vmask_t
                    feats.append(sa_out)
                    step += 1

                    h_mlp = blk.layer_norm2(mix_vec(self.dense_alphas[step]))
                    mlp_out = blk.feed_forward(blk.canon_c(h_mlp))
                    if vmask_t is not None:
                        mlp_out = mlp_out * vmask_t
                    feats.append(mlp_out)
                    step += 1

                outputs = mix_vec(self.dense_alphas[-1])
        else:
            for i, blk in enumerate(self.transformer_blocks):
                if use_structured_cache:
                    lcache = kv_cache.layer(i, step_attn_mask, step_is_causal)
                    outputs = blk(outputs, lcache, positions=eff_positions, valid_mask=vmask_t)
                else:
                    outputs = blk(
                        outputs,
                        kv_cache[i] if kv_cache else None,
                        positions=eff_positions,
                    )

        if use_structured_cache:
            kv_cache.seq_len += seq_t

        if output_ids is None and last_only:
            outputs = outputs[:, -1:, :]

        if (
            output_ids is not None
            and loss_fn is F.cross_entropy
            and not self.chunked_ce
            and z_loss <= 0.0
        ):
            linear_ce = getattr(F, "linear_cross_entropy", None)
            if linear_ce is not None:
                weight = self.token_embedding.unembed.weight
                bias = self.token_embedding.unembed.bias
                device_type = outputs.device.type
                dtype = (
                    torch.get_autocast_dtype(device_type)
                    if torch.is_autocast_enabled(device_type)
                    else weight.dtype
                )
                return linear_ce(
                    outputs.flatten(0, -2).to(dtype),
                    weight.to(dtype),
                    output_ids.flatten(),
                    linear_bias=bias.to(dtype) if bias is not None else None,
                    reduction="none",
                    options=torch.nn.LinearCrossEntropyOptions(),
                ).view_as(output_ids)

        if output_ids is not None and self.chunked_ce:
            seq_len = outputs.shape[1]
            chunk = 512
            if loss_fn is F.cross_entropy:
                if seq_len <= chunk:
                    logits_c = self.token_embedding(input_ids, outputs, embed=False)
                    flat_logits = logits_c.reshape(-1, logits_c.shape[-1])
                    ce_c = loss_fn(flat_logits, output_ids.reshape(-1), reduction="none")
                    if z_loss > 0.0:
                        ce_c = ce_c.float() + float(z_loss) * torch.logsumexp(flat_logits.float(), dim=-1).pow(2)
                    return ce_c.view_as(output_ids)
                losses = []
                for s in range(0, seq_len, chunk):
                    e = min(s + chunk, seq_len)
                    logits_c = self.token_embedding(input_ids, outputs[:, s:e, :], embed=False)
                    flat_logits = logits_c.reshape(-1, logits_c.shape[-1])
                    ce_c = loss_fn(flat_logits, output_ids[:, s:e].reshape(-1), reduction="none")
                    if z_loss > 0.0:
                        ce_c = ce_c.float() + float(z_loss) * torch.logsumexp(flat_logits.float(), dim=-1).pow(2)
                    losses.append(ce_c.view(outputs.shape[0], -1))
                return torch.cat(losses, dim=1)
            losses = []
            for s in range(0, seq_len, chunk):
                e = min(s + chunk, seq_len)
                logits_c = self.token_embedding(input_ids, outputs[:, s:e, :], embed=False).float()
                ce_c = loss_fn(logits_c.transpose(2, 1), output_ids[:, s:e], reduction="none")
                if z_loss > 0.0:
                    ce_c = ce_c + float(z_loss) * torch.logsumexp(logits_c, dim=-1).pow(2)
                losses.append(ce_c)
            return torch.cat(losses, dim=1)

        logits = self.token_embedding(input_ids, outputs, embed=False)
        if output_ids is not None:
            ce = loss_fn(logits.transpose(2, 1), output_ids, reduction="none")
            if z_loss > 0.0:
                ce = ce.float() + float(z_loss) * torch.logsumexp(logits.float(), dim=-1).pow(2)
            return ce
        return logits

    def decayable_parameters(self):
        for mod in self.children():
            if mod is self.token_embedding or mod is self.token_embedding.unembed:
                continue
            for p in mod.parameters():
                yield p

    def undecayable_parameters(self):
        yield self.token_embedding.weight

    def mu_parametrization(self):
        from collections import defaultdict

        params = defaultdict(list)
        for name, p in self.named_parameters():
            decayable = not (
                len(p.size()) == 1
                or "embedding" in name
                or "unembed" in name
                or "lm_head" in name
            )
            size_in = (1 if "embedding" in name else 2) if len(p.size()) >= 2 else 1
            params[(decayable, size_in)].append(p)
        return params

    def num_parameters(self):
        return sum(p.numel() for p in self.parameters())

    def num_parameters_without_embeddings(self):
        emb_p = self.token_embedding.token_embedding.weight.numel() + self.token_embedding.unembed.weight.numel()
        if self.token_embedding.unembed.bias is not None:
            emb_p += self.token_embedding.unembed.bias.numel()
        return sum(p.numel() for p in self.parameters()) - emb_p


def _extract_state_dict(checkpoint: dict) -> dict[str, torch.Tensor]:
    raw = checkpoint["model"] if "model" in checkpoint else checkpoint["state_dict"]
    return {k.replace("_orig_mod.", ""): v for k, v in raw.items()}


def checkpoint_has_k_norm(checkpoint: dict) -> bool:
    """Detect whether a saved checkpoint was trained with K-only L2 normalization.

    Returns ``False`` for all legacy checkpoints that predate ``k_norm`` even when
    rebuilding a ``santa-*`` spec whose new default is ``k_norm=True``.
    """
    state = _extract_state_dict(checkpoint)
    kn_key = next((k for k in state.keys() if k == "k_norm_flag" or k.endswith(".k_norm_flag")), None)
    if kn_key is not None:
        return bool(state[kn_key].item())
    if "k_norm" in checkpoint:
        return bool(checkpoint["k_norm"])
    if "knorm_attn" in checkpoint:
        return bool(checkpoint["knorm_attn"])
    cfg = checkpoint.get("cfg")
    if isinstance(cfg, dict) and "k_norm" in cfg:
        return bool(cfg["k_norm"])
    return False


def transformer_from_checkpoint(checkpoint: dict) -> Transformer:
    """Rebuild a :class:`Transformer` from either a `papote.train` `.pth` or compact `_bf16.pt` checkpoint."""
    state = _extract_state_dict(checkpoint)
    token_emb_key = next(
        k for k in state.keys() if k.endswith("token_embedding.token_embedding.weight")
    )
    vocab_size = int(checkpoint.get("vocab_size", state[token_emb_key].shape[0]))
    ctx_key = next((k for k in state.keys() if k == "context_size" or k.endswith(".context_size")), None)
    rot_key = next((k for k in state.keys() if k == "rotary_flag" or k.endswith(".rotary_flag")), None)
    context_len = int(checkpoint.get("context_size", int(state[ctx_key]) if ctx_key is not None else 512))
    rotary = bool(state[rot_key].item()) if rot_key is not None else True
    k_norm = checkpoint_has_k_norm(checkpoint)

    ff_key = next(
        (k for k, v in state.items() if k.endswith(".feed_forward.2.weight") and v.ndim == 2),
        None,
    )
    extra: dict = {"k_norm": k_norm}
    if ff_key is not None:
        extra["mlp_dim"] = int(state[ff_key].shape[1])

    model_name = checkpoint.get("model_type") or checkpoint.get("model_spec")
    if model_name is not None and model_name in list_models():
        return make_transformer(model_name, vocab_size, context_len, rotary=rotary, **extra)
    if "cfg" in checkpoint and isinstance(checkpoint["cfg"], dict):
        cfg = {**checkpoint["cfg"], **extra}
        return Transformer(vocab_size, context_size=context_len, rotary=rotary, **cfg)
    raise ValueError(f"Cannot infer model architecture from checkpoint keys: {sorted(checkpoint.keys())}")


def extract_model_config(model: Transformer) -> dict:
    """Extract lossless constructor kwargs from a :class:`Transformer` instance."""
    sa0 = model.transformer_blocks[0].sa
    mlp_dim = int(model.transformer_blocks[0].feed_forward[2].in_features)
    rope_base = float(sa0.rotary.base) if hasattr(sa0.rotary, "base") else 10000.0
    cfg: dict = {
        "hidden_size": int(model.token_embedding.hidden_size),
        "num_layers": int(len(model.transformer_blocks)),
        "num_heads": int(sa0.num_heads),
        "head_size": int(sa0.head_size),
        "mlp_dim": mlp_dim,
        "rope_base": rope_base,
        "dense_residual": bool(model.dense_residual),
        "gate_mode": str(model.gate_mode),
        "post_gate": str(model.post_gate),
        "post_gate_mul": bool(model.post_gate_mul),
        "post_gate_norm": bool(model.post_gate_norm),
        "post_gate_act": str(model.post_gate_act),
        "k_norm": bool(getattr(model, "k_norm", False)),
        "zero_q_init": bool(getattr(model, "zero_q_init", False)),
    }
    if model.v_head_size is not None and model.v_head_size != sa0.head_size:
        cfg["v_head_size"] = int(model.v_head_size)
    if model.num_kv_heads is not None and model.num_kv_heads != sa0.num_heads:
        cfg["num_kv_heads"] = int(model.num_kv_heads)
    return cfg


def _encode_bpe_metadata(bpe) -> str:
    raw = bpe.to_json_str().encode("utf-8")
    return base64.b64encode(gzip.compress(raw, compresslevel=6)).decode("ascii")


def _decode_bpe_metadata(meta: dict[str, str]):
    from papote.bpe import BPE

    if "bpe_json_gz_b64" in meta and meta["bpe_json_gz_b64"]:
        raw = gzip.decompress(base64.b64decode(meta["bpe_json_gz_b64"].encode("ascii"))).decode("utf-8")
        return BPE.from_json_str(raw)
    if "bpe_json" in meta and meta["bpe_json"]:
        return BPE.from_json_str(meta["bpe_json"])
    return None


def _parse_safetensors_meta(raw_meta: dict[str, str]) -> dict:
    """Convert flat string safetensors metadata into a Papote checkpoint dict."""
    ckpt: dict = {}
    if raw_meta.get("model_spec"):
        ckpt["model_spec"] = raw_meta["model_spec"]
    if raw_meta.get("vocab_size"):
        ckpt["vocab_size"] = int(raw_meta["vocab_size"])
    if raw_meta.get("context_size"):
        ckpt["context_size"] = int(raw_meta["context_size"])
    if raw_meta.get("k_norm") in ("true", "1", "True"):
        ckpt["k_norm"] = True
    elif raw_meta.get("k_norm") in ("false", "0", "False"):
        ckpt["k_norm"] = False
    if raw_meta.get("cfg"):
        ckpt["cfg"] = json.loads(raw_meta["cfg"])
    if raw_meta.get("meta"):
        extra = json.loads(raw_meta["meta"])
        if isinstance(extra, dict):
            for k, v in extra.items():
                if k not in ckpt:
                    ckpt[k] = v
    return ckpt


def save_safetensors(
    model: Transformer,
    out_path: str | Path,
    *,
    bpe=None,
    model_spec: str | None = None,
    meta: dict | None = None,
    dtype: torch.dtype | None = torch.bfloat16,
) -> Path:
    """Save a :class:`Transformer` (plus config and optional BPE) as a zero-pickle ``.safetensors`` file."""
    from safetensors.torch import save_file

    dst = Path(out_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tensors: dict[str, torch.Tensor] = {}
    for k, v in model.state_dict().items():
        clean_k = k.replace("_orig_mod.", "")
        t = v.detach().cpu()
        if clean_k.endswith(".inv_freq") and t.is_floating_point():
            t = t.float()
        elif dtype is not None and t.is_floating_point():
            t = t.to(dtype)
        tensors[clean_k] = t.contiguous().clone()

    cfg = extract_model_config(model)
    st_meta: dict[str, str] = {
        "format": SAFETENSORS_FORMAT_VERSION,
        "vocab_size": str(int(model.token_embedding.num_tokens)),
        "context_size": str(int(model.context_size.item())),
        "rotary": "true" if bool(model.rotary_flag.item()) else "false",
        "k_norm": "true" if bool(getattr(model, "k_norm", False)) else "false",
        "cfg": json.dumps(cfg, separators=(",", ":")),
    }
    if model_spec:
        st_meta["model_spec"] = str(model_spec)
    if meta:
        serializable = {}
        for mk, mv in meta.items():
            try:
                json.dumps(mv)
                serializable[mk] = mv
            except TypeError:
                pass
        if serializable:
            st_meta["meta"] = json.dumps(serializable, separators=(",", ":"))
    if bpe is not None:
        st_meta["bpe_json_gz_b64"] = _encode_bpe_metadata(bpe)

    tmp = dst.with_name(f".{dst.name}.tmp.{os.getpid()}")
    try:
        save_file(tensors, str(tmp), metadata=st_meta)
        os.replace(tmp, dst)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
    return dst


def peek_safetensors_metadata(path: str | Path) -> dict:
    """Read architecture & parameter summary from a ``.safetensors`` header with ~0 RAM."""
    from safetensors import safe_open

    with safe_open(str(path), framework="pt", device="cpu") as f:
        raw_meta = f.metadata() or {}
        keys = list(f.keys())
        total_params = 0
        weight_dtype = None
        for k in keys:
            sl = f.get_slice(k)
            shape = sl.get_shape()
            n = 1
            for dim in shape:
                n *= int(dim)
            if not (k in ("context_size", "rotary_flag", "k_norm_flag") or k.endswith(".inv_freq")):
                total_params += n
            if weight_dtype is None and k.endswith("token_embedding.token_embedding.weight"):
                weight_dtype = str(sl.get_dtype()).lower()

    parsed = _parse_safetensors_meta(raw_meta)
    cfg = parsed.get("cfg") or {}
    return {
        "format": raw_meta.get("format", "safetensors"),
        "model_spec": parsed.get("model_spec"),
        "vocab_size": parsed.get("vocab_size"),
        "context_size": parsed.get("context_size"),
        "k_norm": parsed.get("k_norm"),
        "cfg": cfg,
        "has_bpe": bool(raw_meta.get("bpe_json_gz_b64") or raw_meta.get("bpe_json")),
        "params_total": total_params,
        "params_total_m": round(total_params / 1e6, 2) if total_params else None,
        "dtype": weight_dtype,
        "num_tensors": len(keys),
        "stage": parsed.get("stage"),
        "post_stage": parsed.get("post_stage"),
        "chatml": parsed.get("chatml"),
        "chat_format": parsed.get("chat_format"),
        "supports_think": parsed.get("supports_think"),
        "opt_step": parsed.get("opt_step"),
        "tokens": parsed.get("tokens"),
    }


def _resolve_default_bpe(bpe_path=None):
    from papote.bpe import BPE

    if bpe_path is not None:
        return BPE.load(str(bpe_path))
    resolved = resolve_asset("bpe")
    if resolved is not None:
        return BPE.load(str(resolved))
    if DEFAULT_BPE_PATH.is_file():
        return BPE.load(str(DEFAULT_BPE_PATH))
    return None


def _load_safetensors_checkpoint(
    path: str | Path,
    *,
    bpe_path=None,
    device=None,
    dtype: torch.dtype | None = torch.float32,
    return_ckpt: bool = False,
):
    from safetensors import safe_open

    with safe_open(str(path), framework="pt", device="cpu") as f:
        raw_meta = f.metadata() or {}
        checkpoint = _parse_safetensors_meta(raw_meta)
        keys = list(f.keys())

        # Infer missing vocab/mlp_dim/context/k_norm directly from tensor slices when absent in metadata
        if "vocab_size" not in checkpoint:
            emb_k = next((k for k in keys if k.endswith("token_embedding.token_embedding.weight")), None)
            if emb_k is not None:
                checkpoint["vocab_size"] = int(f.get_slice(emb_k).get_shape()[0])
        if "context_size" not in checkpoint and "context_size" in keys:
            checkpoint["context_size"] = int(f.get_tensor("context_size").item())
        if "k_norm" not in checkpoint:
            if "k_norm_flag" in keys:
                checkpoint["k_norm"] = bool(f.get_tensor("k_norm_flag").item())
            else:
                checkpoint["k_norm"] = False
        rotary = raw_meta.get("rotary", "true").lower() not in ("false", "0")
        if "rotary_flag" in keys:
            rotary = bool(f.get_tensor("rotary_flag").item())

        ff_k = next((k for k in keys if k.endswith(".feed_forward.2.weight")), None)
        extra: dict = {"k_norm": bool(checkpoint.get("k_norm", False))}
        if ff_k is not None:
            ff_shape = f.get_slice(ff_k).get_shape()
            if len(ff_shape) == 2:
                extra["mlp_dim"] = int(ff_shape[1])
        if isinstance(checkpoint.get("cfg"), dict) and "rope_base" in checkpoint["cfg"]:
            extra["rope_base"] = float(checkpoint["cfg"]["rope_base"])

        bpe = None
        if bpe_path is not None:
            bpe = _resolve_default_bpe(bpe_path)
        else:
            bpe = _decode_bpe_metadata(raw_meta) or _resolve_default_bpe(None)
        if bpe is None:
            raise ValueError(
                "Safetensors checkpoint has no embedded BPE and default 'general_16k_bpe.json' is not installed. "
                "Re-export with embedded BPE or upload general_16k_bpe.json in the Weights & Assets Manager."
            )

        vocab_size = int(checkpoint["vocab_size"])
        context_len = int(checkpoint.get("context_size", 512))
        model_name = checkpoint.get("model_type") or checkpoint.get("model_spec")
        with torch.device("meta"):
            if model_name is not None and model_name in list_models():
                model = make_transformer(model_name, vocab_size, context_len, rotary=rotary, **extra)
            elif isinstance(checkpoint.get("cfg"), dict):
                cfg = {**checkpoint["cfg"], **extra}
                model = Transformer(vocab_size, context_size=context_len, rotary=rotary, **cfg)
            else:
                raise ValueError(
                    "Cannot infer Papote model architecture from safetensors metadata "
                    "(missing 'model_spec' and 'cfg')."
                )

        cast_state: dict[str, torch.Tensor] = {}
        for k in keys:
            v = f.get_tensor(k)
            if k.endswith(".inv_freq") and v.is_floating_point():
                cast_state[k] = v.float() if v.dtype != torch.float32 else v
            elif dtype is not None and v.is_floating_point() and v.dtype != dtype:
                cast_state[k] = v.to(dtype)
            else:
                cast_state[k] = v
        if getattr(model, "k_norm", False) and "k_norm_flag" not in cast_state:
            cast_state["k_norm_flag"] = torch.tensor(True)
        model.load_state_dict(cast_state, strict=True, assign=True)
        del cast_state

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device)
    if device.type != "cpu":
        model = model.to(device)
    model = model.eval()
    if return_ckpt:
        return model, bpe, checkpoint
    return model, bpe


def validate_checkpoint_file(path: str | Path, *, allow_pickle: bool = False) -> dict:
    """Validate a candidate checkpoint file safely without instantiating model weights in RAM."""
    p = Path(path)
    low = p.name.lower()
    if low.endswith(".safetensors"):
        from safetensors import safe_open

        meta = peek_safetensors_metadata(p)
        with safe_open(str(p), framework="pt", device="cpu") as f:
            raw_meta = f.metadata() or {}
            keys = set(f.keys())
            emb_k = next((k for k in keys if k.endswith("token_embedding.token_embedding.weight")), None)
            if emb_k is None:
                raise ValueError("Invalid Papote safetensors file: missing token_embedding weights.")
            vocab_size = int(meta.get("vocab_size") or f.get_slice(emb_k).get_shape()[0])
            context_len = int(meta.get("context_size") or (int(f.get_tensor("context_size").item()) if "context_size" in keys else 512))
            rotary = raw_meta.get("rotary", "true").lower() not in ("false", "0")
            ff_k = next((k for k in keys if k.endswith(".feed_forward.2.weight")), None)
            extra = {"k_norm": bool(meta.get("k_norm", False))}
            if ff_k is not None:
                extra["mlp_dim"] = int(f.get_slice(ff_k).get_shape()[1])
            model_name = meta.get("model_spec")
            with torch.device("meta"):
                if model_name and model_name in list_models():
                    m_meta = make_transformer(model_name, vocab_size, context_len, rotary=rotary, **extra)
                elif isinstance(meta.get("cfg"), dict) and meta["cfg"]:
                    m_meta = Transformer(vocab_size, context_size=context_len, rotary=rotary, **{**meta["cfg"], **extra})
                else:
                    raise ValueError("Safetensors metadata must include 'model_spec' or 'cfg'.")
            expected_keys = set(m_meta.state_dict().keys())
            missing = expected_keys - keys - ({"k_norm_flag"} if getattr(m_meta, "k_norm", False) else set())
            if missing:
                raise ValueError(f"Safetensors file is missing {len(missing)} required tensors (e.g. {sorted(missing)[:3]}).")
        return {**meta, "format": "safetensors", "valid": True}

    if not (low.endswith(".pt") or low.endswith(".pth")):
        raise ValueError("Unsupported file extension. Upload a .safetensors or .pt checkpoint.")
    if low.endswith(".pth") and not allow_pickle:
        raise ValueError(
            "Legacy pickled .pth checkpoints are disabled for security. "
            "Export to .safetensors with scripts/export_safetensors.py first."
        )

    try:
        try:
            ck = torch.load(p, map_location="cpu", weights_only=True, mmap=True)
        except (RuntimeError, ValueError, TypeError):
            ck = torch.load(p, map_location="cpu", weights_only=True)
    except Exception as exc:
        if not allow_pickle:
            raise ValueError(
                "Checkpoint requires unsafe pickle deserialization (disabled on this server). "
                "Convert it to self-contained .safetensors via scripts/export_safetensors.py."
            ) from exc
        ck = torch.load(p, map_location="cpu", weights_only=False)

    if not isinstance(ck, dict) or ("state_dict" not in ck and "model" not in ck):
        raise ValueError("Invalid PyTorch checkpoint: expected a dict with 'state_dict' or 'model'.")
    with torch.device("meta"):
        m_meta = transformer_from_checkpoint(ck)
    tot_p = int(sum(param.numel() for param in m_meta.parameters()))
    has_bpe = "bpe" in ck
    spec = ck.get("model_spec") or ck.get("model_type") or "custom"
    ctx = int(ck.get("context_size", int(m_meta.context_size.item())))
    del ck, m_meta
    return {
        "format": "pth" if low.endswith(".pth") else "pt",
        "model_spec": spec,
        "context_size": ctx,
        "has_bpe": has_bpe,
        "params_total_m": round(tot_p / 1e6, 2),
        "valid": True,
    }


def convert_checkpoint_to_safetensors(
    src_path: str | Path,
    dst_path: str | Path,
    *,
    bpe_path: str | Path | None = None,
    dtype: torch.dtype | None = torch.bfloat16,
    allow_pickle: bool = True,
) -> dict:
    """Convert any Papote ``.pt`` / ``.pth`` checkpoint to a self-contained ``.safetensors`` file."""
    model, bpe, ck = load_checkpoint(
        str(src_path),
        bpe_path=bpe_path,
        device="cpu",
        dtype=dtype,
        return_ckpt=True,
        allow_pickle=allow_pickle,
    )
    meta = {
        k: ck[k]
        for k in (
            "opt_step",
            "tokens",
            "stage",
            "post_stage",
            "chatml",
            "chat_format",
            "supports_think",
            "recipe",
            "eval512",
            "eval2048",
            "floor_frac",
            "start_frac",
            "total_steps",
        )
        if isinstance(ck, dict) and k in ck
    }
    model_spec = ck.get("model_spec") or ck.get("model_type") if isinstance(ck, dict) else None
    out = save_safetensors(model, dst_path, bpe=bpe, model_spec=model_spec, meta=meta, dtype=dtype)
    del model, ck
    return peek_safetensors_metadata(out)


def load_checkpoint(
    path,
    bpe_path=None,
    device=None,
    dtype: torch.dtype | None = torch.float32,
    return_ckpt: bool = False,
    allow_pickle: bool = True,
):
    """Load any Papote checkpoint (``.safetensors``, ``.pt``, or ``.pth``) and return ``(model, bpe)``.

    Uses zero-pickle ``safetensors`` mmap when loading ``.safetensors`` files, and
    ``weights_only=True`` + ``mmap=True`` + ``torch.device('meta')`` + ``assign=True``
    for PyTorch checkpoints (falling back to ``weights_only=False`` only when
    ``allow_pickle=True``).
    """
    p = Path(path)
    if p.name.lower().endswith(".safetensors"):
        return _load_safetensors_checkpoint(
            p, bpe_path=bpe_path, device=device, dtype=dtype, return_ckpt=return_ckpt
        )

    import __main__
    from papote.bpe import BPE
    from papote.utils import LogCtxLoss

    if not hasattr(__main__, "LogCtxLoss"):
        __main__.LogCtxLoss = LogCtxLoss

    checkpoint = None
    try:
        try:
            checkpoint = torch.load(p, map_location="cpu", weights_only=True, mmap=True)
        except (RuntimeError, ValueError, TypeError):
            checkpoint = torch.load(p, map_location="cpu", weights_only=True)
    except Exception as exc:
        if not allow_pickle:
            raise ValueError(
                f"Refusing to unpickle '{p.name}' because pickle loading is disabled. "
                "Convert to .safetensors or weights-only .pt."
            ) from exc
        try:
            checkpoint = torch.load(p, map_location="cpu", weights_only=False, mmap=True)
        except (RuntimeError, ValueError, TypeError):
            checkpoint = torch.load(p, map_location="cpu", weights_only=False)

    if bpe_path is not None:
        bpe = BPE.load(str(bpe_path))
    elif "bpe" in checkpoint:
        bpe = BPE()
        bpe.load_state_dict(checkpoint["bpe"])
    else:
        bpe = _resolve_default_bpe(None)
        if bpe is None:
            raise ValueError(
                "Checkpoint has no embedded 'bpe' and 'general_16k_bpe.json' is not installed. "
                "Upload general_16k_bpe.json in the Weights & Assets Manager or convert the checkpoint to .safetensors."
            )

    with torch.device("meta"):
        model = transformer_from_checkpoint(checkpoint)
    state = _extract_state_dict(checkpoint)
    if getattr(model, "k_norm", False) and "k_norm_flag" not in state:
        state["k_norm_flag"] = torch.tensor(True)

    cast_state = {}
    for k, v in state.items():
        if k.endswith(".inv_freq") and v.is_floating_point():
            # Always keep RoPE inv_freq in FP32 so long-context frequencies stay exact.
            cast_state[k] = v.float() if v.dtype != torch.float32 else v
        elif dtype is not None and v.is_floating_point() and v.dtype != dtype:
            cast_state[k] = v.to(dtype)
        else:
            cast_state[k] = v
    model.load_state_dict(cast_state, strict=True, assign=True)
    del state, cast_state

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device)
    if device.type != "cpu":
        model = model.to(device)
    model = model.eval()
    if return_ckpt:
        return model, bpe, checkpoint
    del checkpoint
    return model, bpe


def list_models():
    from model_specs.tiny import list_models as tiny
    from model_specs.fim import list_models as fim
    from model_specs.chinchilla import list_models as chinchilla

    return {
        **tiny(),
        **fim(),
        **chinchilla(),
    }


def make_transformer(size, vocab_size, context_len, **kwargs):
    """Instantiate a registered Papote :class:`Transformer` by spec name (e.g. ``'santa-m-wide'``)."""
    models = list_models()
    return Transformer(
        vocab_size,
        context_size=context_len,
        **{**models[size], **kwargs},
    )
