import math
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchelie.utils as tu


DEFAULT_BPE_PATH = Path("benchmarks/assets/general_16k_bpe.json")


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

    def forward(self, x):
        # Single-pad causal depthwise conv (exact match to Conv1d, fuses cleanly under compile)
        w = self.weight.squeeze(1).to(x.dtype)  # [D, K]
        k_size = self.kernel_size
        seq_len = x.shape[1]
        if k_size <= 1:
            return x * w[:, -1]
        xp = F.pad(x, (0, 0, k_size - 1, 0))
        out = xp[:, k_size - 1 : k_size - 1 + seq_len] * w[:, k_size - 1]
        for k in range(1, k_size):
            out = out + xp[:, k_size - 1 - k : k_size - 1 - k + seq_len] * w[:, k_size - 1 - k]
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
            t = torch.arange(self.max_seq_len, device=self.inv_freq.device, dtype=self.inv_freq.dtype)
            freqs = torch.einsum("i,j->ij", t, self.inv_freq)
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
            and int(positions.max()) + 1 <= self.cos_cached.shape[0]
        ):
            cos_cached, sin_cached = (
                (self.cos_cached_bf16, self.sin_cached_bf16)
                if use_bf16_cache
                else (self.cos_cached, self.sin_cached)
            )
        else:
            key = self._cache_key(device)
            cos_cached, sin_cached, cached_len = self._cache.get(key, (None, None, 0))
            needed_len = seq_len if positions is None else int(positions.max()) + 1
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

        self.fc = tu.constant_init(nn.Linear(inner_v, hidden_size, bias=False), 0)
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

        if kv_cache is not None:
            k = torch.cat([kv_cache[0], k], dim=2)
            v = torch.cat([kv_cache[1], v], dim=2)
            kv_cache[:] = [k, v]

        q, k, v = self.rotary(q, k, v, positions=positions)

        sdpa_scale = None
        if self.k_norm:
            k = F.normalize(k.float(), dim=-1, eps=1e-6).to(q.dtype)
            sdpa_scale = 1.0

        if self.bf16_sdpa:
            att = F.scaled_dot_product_attention(
                q, k, v, is_causal=kv_cache is None, scale=sdpa_scale, enable_gqa=(h_kv != h)
            ).to(x.dtype)
        else:
            att = F.scaled_dot_product_attention(
                q.float(), k.float(), v.float(), is_causal=kv_cache is None, scale=sdpa_scale, enable_gqa=(h_kv != h)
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
        self.qkv = tu.xavier(
            nn.Linear(hidden_size, head_size * num_heads + 2 * head_size, bias=False)
        )
        self.norm = nn.LayerNorm(self.qkv.out_features)
        self.fc = tu.constant_init(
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
            tu.constant_init(nn.Linear(eff_mlp_dim, hidden_size, bias=False), 0),
        )

    def forward(self, x, kv_cache=None, positions=None):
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
            tu.xavier(self.unembed)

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
    ):
        if kv_cache is not None and len(kv_cache) != len(self.transformer_blocks):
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

        if self.dense_residual:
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
                feats.append(
                    blk.sa(
                        blk.canon_a(h_sa),
                        kv_cache[i] if kv_cache else None,
                        positions=positions,
                    )
                )
                step += 1

                h_mlp = blk.layer_norm2(mix_vec(self.dense_alphas[step]))
                feats.append(blk.feed_forward(blk.canon_c(h_mlp)))
                step += 1

            outputs = mix_vec(self.dense_alphas[-1])
        else:
            for i, blk in enumerate(self.transformer_blocks):
                outputs = blk(
                    outputs,
                    kv_cache[i] if kv_cache else None,
                    positions=positions,
                )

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


def load_checkpoint(
    path,
    bpe_path=None,
    device=None,
    dtype: torch.dtype | None = torch.float32,
    return_ckpt: bool = False,
):
    """Load any Papote checkpoint (``.pth`` or compact ``_bf16.pt``) and return ``(model, bpe)``.

    Handles PyTorch 2.6+ ``weights_only=False``, compiled (``_orig_mod.``) and uncompiled
    state dicts, RoPE context/base restoration, legacy vs ``k_norm`` Santa compatibility,
    and automatic BPE fallback to ``benchmarks/assets/general_16k_bpe.json`` when a compact
    checkpoint omits ``"bpe"``.
    """
    import __main__
    from papote.bpe import BPE

    if not hasattr(__main__, "LogCtxLoss"):
        from papote.train import LogCtxLoss

        __main__.LogCtxLoss = LogCtxLoss

    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if bpe_path is not None:
        bpe = BPE.load(str(bpe_path))
    elif "bpe" in checkpoint:
        bpe = BPE()
        bpe.load_state_dict(checkpoint["bpe"])
    elif DEFAULT_BPE_PATH.is_file():
        bpe = BPE.load(str(DEFAULT_BPE_PATH))
    else:
        raise ValueError("Checkpoint has no embedded 'bpe'; pass bpe_path explicitly.")

    model = transformer_from_checkpoint(checkpoint)
    state = _extract_state_dict(checkpoint)
    if getattr(model, "k_norm", False) and "k_norm_flag" not in state:
        state["k_norm_flag"] = torch.tensor(True)
    if dtype is not None:
        state = {k: (v.to(dtype) if v.is_floating_point() else v) for k, v in state.items()}
    model.load_state_dict(state, strict=True)
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device).eval()
    if return_ckpt:
        return model, bpe, checkpoint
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
