import math
import torch
import torch.nn as nn
import torchelie.utils as tu
import torchelie.nn as tnn
import torch.nn.functional as F
from torchelie.nn import ChannelNorm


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
    r"""Inject some information about the relative or absolute position of the tokens
    in the sequence. The positional encodings have the same dimension as
    the embeddings, so that the two can be summed. Here, we use sine and cosine
    functions of different frequencies.
    """

    def __init__(self, embedding_dim, max_seq_length=5000):
        super().__init__()

        import math

        pe = torch.zeros(max_seq_length, embedding_dim)
        position = torch.arange(0, max_seq_length, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, embedding_dim, 2).float()
            * (-math.log(10000.0) / embedding_dim)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)

        pe = pe.unsqueeze(0)
        self.register_buffer("pe", pe, persistent=False)

    def forward(self, input_ids):
        r"""Inputs of forward function
        Args:
            x: the sequence fed to the positional encoder model (required).
        Shape:
            x: [batch size, sequence length, embed dim]
            output: [batch size, sequence length, embed dim]
        Examples:
            >>> output = pos_encoder(x)
        """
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
        else:
            self.max_seq_len = None
            self.cos_cached = None
            self.sin_cached = None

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
        if (
            self.cos_cached is not None
            and positions is None
            and seq_len <= self.cos_cached.shape[0]
        ):
            cos_cached, sin_cached = self.cos_cached, self.sin_cached
        elif (
            self.cos_cached is not None
            and positions is not None
            and int(positions.max()) + 1 <= self.cos_cached.shape[0]
        ):
            cos_cached, sin_cached = self.cos_cached, self.sin_cached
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
            # default layout already matches (seq_len, dim)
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

    # rotary pos emb helpers:

    def rotate_half(self, x: torch.Tensor) -> torch.Tensor:
        x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2 :]
        return torch.cat(
            (-x2, x1), dim=x1.ndim - 1
        )  # dim=-1 triggers a bug in torch < 1.8.0

    def apply_rotary_pos_emb(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> torch.Tensor:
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
    """Sinusoidal with scaling (see FLASH paper)."""

    def __init__(self, embedding_dim, max_seq_length):
        super().__init__(embedding_dim, max_seq_length)
        self.scale_factor = torch.nn.Parameter(torch.tensor([1.0 / embedding_dim**0.5]))

    def forward(self, input_ids):
        r"""Inputs of forward function
        Args:
            x: the sequence fed to the positional encoder model (required).
        Shape:
            x: [batch size, sequence length, embed dim]
            output: [batch size, sequence length, embed dim]
        Examples:
            >>> output = pos_encoder(x)
        """
        return self.scale_factor * self.pe[:, : input_ids.shape[1], :]


class SelfAttention(nn.Module):
    def __init__(
        self,
        hidden_size,
        num_heads,
        head_size,
        rotary=True,
        bf16_sdpa=True,
        max_seq_len=None,
        rope_base=10000.0,
    ):
        super().__init__()
        self.num_heads = num_heads
        self.head_size = head_size
        self.bf16_sdpa = bf16_sdpa
        self.qkv = fan_in_init(nn.Linear(hidden_size, head_size * num_heads * 4))
        self.fc = tu.constant_init(
            nn.Linear(head_size * num_heads, hidden_size, bias=False), 0
        )
        self.rotary = (
            Rotary(head_size, base=rope_base, max_seq_len=max_seq_len)
            if rotary
            else NoRotary()
        )

    def forward(self, x, kv_cache=None, positions=None):
        b, l, h, d = x.shape[0], x.shape[1], self.num_heads, self.head_size
        # bld -> (q/k/v)bhld
        qkv = self.qkv(x).reshape(b, l, 4, h, d).permute(2, 0, 3, 1, 4)
        q, k, v, g = qkv
        if kv_cache is not None:
            # update k, v
            k, v = (
                torch.cat([kv_cache[0], k], dim=2),
                torch.cat([kv_cache[1], v], dim=2),
            )
            # update cache
            kv_cache[:] = [k, v]
        q, k, v = self.rotary(q, k, v, positions=positions)
        if self.bf16_sdpa:
            att = nn.functional.scaled_dot_product_attention(
                q, k, v, is_causal=kv_cache is None
            ).to(x.dtype) * torch.sigmoid(g)
        else:
            att = nn.functional.scaled_dot_product_attention(
                q.float(), k.float(), v.float(), is_causal=kv_cache is None
            ).to(x.dtype) * torch.sigmoid(g)
        # bhld -> blhd
        att = att.permute(0, 2, 1, 3).contiguous().reshape(b, l, h * d)
        return self.fc(att)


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
        # bld -> (q/k/v)bhld
        qkv = self.norm(self.qkv(x)).reshape(b, l, -1, d).permute(2, 0, 1, 3)
        q, k, v = (
            qkv[2:].transpose(0, 1),
            qkv[0:1].transpose(0, 1),
            qkv[1:2].transpose(0, 1),
        )
        if kv_cache is not None:
            # update k, v
            k, v = (
                torch.cat([kv_cache[0], k], dim=2),
                torch.cat([kv_cache[1], v], dim=2),
            )
            # update cache
            kv_cache[:] = [k, v]
        att = nn.functional.scaled_dot_product_attention(
            q, k, v, is_causal=kv_cache is None
        )
        # bhld -> blhd
        att = att.permute(0, 2, 1, 3).contiguous().reshape(b, l, h * d)
        return self.fc(att)


class GEGLU(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x, gate = x.chunk(2, dim=-1)
        return x * F.gelu(gate)


def default_swiglu_dim(hidden_size: int) -> int:
    """Standard (8/3) * d SwiGLU hidden width (8*d^2 params), rounded to a tensor-core friendly multiple."""
    raw = (8 * hidden_size) // 3
    mult = 64 if hidden_size >= 64 else 8
    return max(mult, ((raw + mult // 2) // mult) * mult)


class SwiGLU(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x, gate = x.chunk(2, dim=-1)
        return x * F.silu(gate)


class TransformerBlock(nn.Module):
    def __init__(
        self,
        hidden_size,
        num_heads,
        head_size,
        rotary=True,
        bf16_sdpa=True,
        max_seq_len=None,
        rope_base=10000.0,
        mlp_dim=None,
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
        x = (
            self.sa(self.canon_a(self.layer_norm1(x)), kv_cache, positions=positions)
            + x
        )
        x = self.feed_forward(self.canon_c(self.layer_norm2(x))) + x
        return x


class TokenDict(nn.Module):
    def __init__(self, num_tokens, hidden_size, tied_embedding=False, unembed_init="zero"):
        super().__init__()
        self.num_tokens = num_tokens
        self.hidden_size = hidden_size
        self.token_embedding = fan_in_init(
            nn.Embedding(num_tokens, hidden_size),
        )
        self.unembed = nn.Linear(hidden_size, num_tokens, bias=True)

        if tied_embedding:
            self.unembed.weight = self.token_embedding.weight
        elif unembed_init == "zero":
            nn.init.zeros_(self.unembed.weight)
            nn.init.zeros_(self.unembed.bias)
        else:
            # Keep the predictor live while starting with modest logit variance.
            tu.xavier(self.unembed)

    def forward(self, input_ids, latents, embed=True):
        if embed:
            return self.token_embedding(input_ids)
        else:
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
        num_tokens,
        hidden_size,
        num_layers,
        num_heads,
        head_size,
        context_size,
        rotary: bool = True,
        bf16_sdpa: bool = True,
        chunked_ce: bool = True,
        unembed_init: str = "zero",
        rope_base: float = 10000.0,
        dense_residual: bool = False,
        mlp_dim: int | None = None,
    ):
        super().__init__()
        self.register_buffer("context_size", torch.tensor(context_size))
        self.register_buffer("rotary_flag", torch.tensor(rotary))
        self.bf16_sdpa = bool(bf16_sdpa)
        self.chunked_ce = bool(chunked_ce)
        self.dense_residual = bool(dense_residual)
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
                )
                for _ in range(num_layers)
            ]
        )
        self.dense_alphas = (
            nn.ParameterList(
                nn.Parameter(torch.ones(k + 1)) for k in range(2 * num_layers + 1)
            )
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
        assert (
            len(dup_undecay) == 0
        ), f"Duplicated undecayable parameters: {dup_undecay}"

    def forward(
        self,
        input_ids,
        kv_cache=None,
        output_ids=None,
        loss_fn=F.cross_entropy,
        positions=None,
    ):
        # - all kinds of l2 norm were worse than none
        # - all different ways to plug in positional embedding were worse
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
            offset = 0
        else:
            offset = kv_cache[0][0].shape[2] if kv_cache is not None else 0
        # print(offset, len(kv_cache), kv_cache[0][0].shape if kv_cache else None, kv_cache[0][1].shape if kv_cache else None)
        outputs = self.token_embedding(input_ids, latents=None, embed=True)
        if torch.is_autocast_enabled(outputs.device.type):
            outputs = outputs.to(torch.get_autocast_dtype(outputs.device.type))
        outputs = self.layer_norm_in(outputs)
        # pos = self.positional_embedding[:, offset:outputs.size(1) + offset]

        def do(f, *args, **kwargs):
            return f(*args, **kwargs)

        if self.dense_residual:
            feats = [outputs]

            def mix(k):
                a = self.dense_alphas[k].to(outputs.dtype)
                h = a[0] * feats[0]
                for j in range(1, len(feats)):
                    h = h + a[j] * feats[j]
                return h

            for i, blk in enumerate(self.transformer_blocks):
                feats.append(
                    blk.sa(
                        blk.canon_a(blk.layer_norm1(mix(2 * i))),
                        kv_cache[i] if kv_cache else None,
                        positions=positions,
                    )
                )
                feats.append(
                    blk.feed_forward(blk.canon_c(blk.layer_norm2(mix(2 * i + 1))))
                )
            outputs = mix(-1)
        else:
            for i, transformer_block in enumerate(self.transformer_blocks):
                f = do  # if i % 2 == 0 else torch.utils.checkpoint.checkpoint
                outputs = f(
                    transformer_block,
                    outputs,
                    kv_cache[i] if kv_cache else None,
                    positions=positions,
                )
        if output_ids is not None and loss_fn is F.cross_entropy and not self.chunked_ce:
            linear_ce = getattr(F, "linear_cross_entropy", None)
            if linear_ce is not None:
                weight = self.token_embedding.unembed.weight
                bias = self.token_embedding.unembed.bias
                device_type = outputs.device.type
                # The chunked loss uses out= matmuls, which bypass autocast.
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
                    return loss_fn(
                        logits_c.reshape(-1, logits_c.shape[-1]),
                        output_ids.reshape(-1),
                        reduction="none",
                    ).view_as(output_ids)
                losses = []
                for s in range(0, seq_len, chunk):
                    e = min(s + chunk, seq_len)
                    logits_c = self.token_embedding(
                        input_ids, outputs[:, s:e, :], embed=False
                    )
                    losses.append(
                        loss_fn(
                            logits_c.reshape(-1, logits_c.shape[-1]),
                            output_ids[:, s:e].reshape(-1),
                            reduction="none",
                        ).view(outputs.shape[0], -1)
                    )
                return torch.cat(losses, dim=1)
            losses = []
            for s in range(0, seq_len, chunk):
                e = min(s + chunk, seq_len)
                logits_c = self.token_embedding(
                    input_ids, outputs[:, s:e, :], embed=False
                ).float()
                losses.append(
                    loss_fn(logits_c.transpose(2, 1), output_ids[:, s:e], reduction="none")
                )
            return torch.cat(losses, dim=1)

        logits = self.token_embedding(input_ids, outputs, embed=False)
        if output_ids is not None:
            return loss_fn(logits.transpose(2, 1), output_ids, reduction="none")
        return logits

    def decayable_parameters(self):
        for mod in self.children():
            if mod is self.token_embedding or mod is self.token_embedding.unembed:
                continue
            for p in mod.parameters():
                yield p

    def undecayable_parameters(self):
        # yield self.positional_embedding
        yield self.token_embedding.weight

    def mu_parametrization(self):
        from collections import defaultdict

        params = defaultdict(list)
        for name, p in self.named_parameters():
            # if 'unembed' in name: continue
            decayable = not (
                len(p.size()) == 1
                or "embedding" in name
                or "unembed" in name
                or "lm_head" in name
            )
            if len(p.size()) >= 2:
                size_in = (
                    1 if "embedding" in name else 2
                )  # p.view(p.size(0), -1).size(1))
            else:
                size_in = 1
            params[(decayable, size_in)].append(p)
        return params

    def num_parameters(self):
        return sum(p.numel() for p in self.parameters())

    def num_parameters_without_embeddings(self):
        return (
            sum(p.numel() for p in self.parameters())
            -
            # self.token_embedding.weight.numel() -
            # self.positional_embedding.numel() -
            self.token_embedding.unembed.weight.numel()
        )


def transformer_from_checkpoint(checkpoint):
    """Rebuild a :class:`Transformer` from a training checkpoint."""
    state = checkpoint["model"]
    token_emb_key = next(
        k for k in state.keys() if k.endswith("token_embedding.token_embedding.weight")
    )
    vocab_size = state[token_emb_key].shape[0]
    ctx_key = next((k for k in state.keys() if k == "context_size" or k.endswith(".context_size")), None)
    rot_key = next((k for k in state.keys() if k == "rotary_flag" or k.endswith(".rotary_flag")), None)
    context_len = int(state[ctx_key]) if ctx_key is not None else 512
    rotary = bool(state[rot_key].item()) if rot_key is not None else True
    ff_key = next(
        (k for k in state.keys() if k.endswith(".feed_forward.2.weight")), None
    )
    extra = {"mlp_dim": int(state[ff_key].shape[1])} if ff_key is not None else {}
    return make_transformer(
        checkpoint["model_type"],
        vocab_size,
        context_len,
        rotary=rotary,
        **extra,
    )


def load_checkpoint(path, device=None):
    """Load a Papote ``.pth`` checkpoint and return ``(model, bpe)`` ready for inference.

    Handles PyTorch 2.6+ ``weights_only=False``, compiled (``_orig_mod.``) and
    uncompiled state dicts, RoPE context/base restoration, and device placement.
    """
    import __main__
    from papote.bpe import BPE

    if not hasattr(__main__, "LogCtxLoss"):
        from papote.train import LogCtxLoss

        __main__.LogCtxLoss = LogCtxLoss

    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    bpe = BPE()
    bpe.load_state_dict(checkpoint["bpe"])

    model = transformer_from_checkpoint(checkpoint)
    state = {k.replace("_orig_mod.", ""): v for k, v in checkpoint["model"].items()}
    model.load_state_dict(state, strict=True)
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device).eval()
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
    """
    For a vocab size of 4096 and a context of 512:

    tiny-1M
        0.88704 M params
        0.329984 M params without embeddings

    tiny-3M
        2.42944 M params
        1.315328 M params without embeddings

    tiny-8M
        7.48032 M params
        5.252096 M params without embeddings

    tiny-28M
        25.4464 M params
        20.989952 M params without embeddings

    tiny-33M
        30.292992 M params
        23.60832 M params without embeddings

    fim-xxs
        12.200448 M params
        8.858112 M params without embeddings

    fim-xs
        25.4464 M params
        20.989952 M params without embeddings

    fim-s
        77.503488 M params
        70.818816 M params without embeddings

    fim-m
        260.673536 M params
        251.76064 M params without embeddings

    fim-l
        579.753984 M params
        566.38464 M params without embeddings

    fim-xl
        1024.663552 M params
        1006.83776 M params without embeddings

    fim-xxl
        2119.77216 M params
        2097.48992 M params without embeddings

    fim-xxxl
        5404.901376 M params
        5369.249792 M params without embeddings

    chinchilla-44M
        25.4464 M params
        20.989952 M params without embeddings

    chinchilla-57M
        34.896384 M params
        29.88288 M params without embeddings

    chinchilla-74M
        46.55872 M params
        40.98816 M params without embeddings

    chinchilla-90M
        58.8544 M params
        53.28384 M params without embeddings

    chinchilla-106M
        71.15008 M params
        65.57952 M params without embeddings

    chinchilla-117M
        77.503488 M params
        70.818816 M params without embeddings

    chinchilla-140M
        95.207424 M params
        88.522752 M params without embeddings

    chinchilla-163M
        112.91136 M params
        106.226688 M params without embeddings

    chinchilla-175M
        120.246784 M params
        112.448 M params without embeddings

    chinchilla-196M
        136.310272 M params
        128.511488 M params without embeddings

    chinchilla-217M
        152.37376 M params
        144.574976 M params without embeddings

    chinchilla-251M
        176.754688 M params
        167.841792 M params without embeddings

    chinchilla-278M
        197.7344 M params
        188.821504 M params without embeddings

    chinchilla-306M
        218.714112 M params
        209.801216 M params without embeddings

    chinchilla-425M
        306.1504 M params
        295.00928 M params without embeddings

    chinchilla-489M
        355.31776 M params
        344.17664 M params without embeddings

    chinchilla-509M
        369.20576 M params
        356.950528 M params without embeddings

    chinchilla-552M
        404.48512 M params
        393.344 M params without embeddings

    chinchilla-587M
        428.696576 M params
        416.441344 M params without embeddings

    chinchilla-632M
        461.758464 M params
        448.38912 M params without embeddings

    chinchilla-664M
        488.187392 M params
        475.93216 M params without embeddings

    chinchilla-724M
        532.555776 M params
        519.186432 M params without embeddings

    chinchilla-816M
        603.353088 M params
        589.983744 M params without embeddings

    chinchilla-893M
        658.000896 M params
        642.403328 M params without embeddings

    chinchilla-1018M
        754.36032 M params
        738.762752 M params without embeddings

    chinchilla-1143M
        850.719744 M params
        835.122176 M params without embeddings

    chinchilla-1266M
        940.761088 M params
        922.935296 M params without embeddings

    chinchilla-1424M
        1060.834816 M params
        1041.894912 M params without embeddings

    chinchilla-1429M
        1066.614784 M params
        1048.788992 M params without embeddings

    chinchilla-1593M
        1192.46848 M params
        1174.642688 M params without embeddings

    chinchilla-1609M
        1202.910208 M params
        1183.970304 M params without embeddings

    chinchilla-1731M
        1294.304256 M params
        1274.25024 M params without embeddings

    chinchilla-1794M
        1344.9856 M params
        1326.045696 M params without embeddings

    chinchilla-2007M
        1506.67776 M params
        1486.623744 M params without embeddings

    chinchilla-2283M
        1719.051264 M params
        1698.997248 M params without embeddings

    chinchilla-2298M
        1726.49472 M params
        1704.21248 M params without embeddings

    chinchilla-2639M
        1988.67968 M params
        1966.39744 M params without embeddings

    chinchilla-2980M
        2250.86464 M params
        2228.5824 M params without embeddings

    chinchilla-3530M
        2674.463232 M params
        2651.06688 M params without embeddings

    chinchilla-3802M
        2879.675392 M params
        2855.164928 M params without embeddings

    chinchilla-4084M
        3091.96544 M params
        3066.340864 M params without embeddings

    tiny-X models from https://arxiv.org/abs/2305.07759
    fim-X models from https://arxiv.org/abs/2207.14255
    """
    models = list_models()
    return Transformer(
        vocab_size,
        context_size=context_len,
        **{**models[size], **kwargs},
    )
