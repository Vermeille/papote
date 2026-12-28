"""Canonical Papote model specifications: standard FIM ladder and Santa scale ladder.

Santa architecture (locked-in baseline):
  Qwen elementwise attention gate (`gate_mode="elementwise"`)
  + multiplicative sigmoid per-head posterior gate (`post_gate="feat64"`, `post_gate_norm=False`)
  + K-only L2-normalized keys (`k_norm=True`, `scale=1.0`, Q unnormalized, native Flash/cuDNN SDPA)
  + zero-initialized query projection (`zero_q_init=True`: `W_q=0, b_q=0` at step 0)
  + plain sublayer-granular dense residual (`dense_residual=True`).

The `santa-*-wide` ladder targets consumer-GPU wall-clock efficiency (`D/L ~ 85-105`,
capped `d_qk = d_v = 64` for fast FlashAttention-2 / cuDNN SDPA on SM89).
"""

_SANTA_BASE = {
    "dense_residual": True,
    "post_gate": "feat64",
    "post_gate_mul": True,
    "post_gate_act": "sigmoid",
    "post_gate_norm": False,
    "k_norm": True,
    "zero_q_init": True,
}


def list_models():
    return {
        # Standard transformer ladder (Qwen gate, SwiGLU)
        "fim-xxs": {
            "hidden_size": 384,
            "num_heads": 6,
            "head_size": 64,
            "num_layers": 6,
        },
        "fim-xs": {
            "hidden_size": 512,
            "num_heads": 8,
            "head_size": 64,
            "num_layers": 8,
        },
        "fim-s": {
            "hidden_size": 768,
            "num_heads": 12,
            "head_size": 64,
            "num_layers": 12,
        },
        "fim-m": {
            "hidden_size": 1024,
            "num_heads": 16,
            "head_size": 64,
            "num_layers": 24,
        },
        "fim-l": {
            "hidden_size": 1536,
            "num_heads": 16,
            "head_size": 96,
            "num_layers": 24,
        },
        "fim-xl": {
            "hidden_size": 2048,
            "num_heads": 16,
            "head_size": 128,
            "num_layers": 24,
        },
        "fim-xxl": {
            "hidden_size": 2560,
            "num_heads": 32,
            "head_size": 80,
            "num_layers": 32,
        },
        "fim-xxxl": {
            "hidden_size": 4096,
            "num_heads": 32,
            "head_size": 128,
            "num_layers": 32,
        },
        "fim-xs-dense": {
            "hidden_size": 512,
            "num_heads": 8,
            "head_size": 64,
            "num_layers": 8,
            "dense_residual": True,
        },
        # Classic Santa ladder (aspect ratio D/L = 64)
        "santa-mini": {
            "hidden_size": 256,
            "num_heads": 4,
            "head_size": 64,
            "num_layers": 4,
            "mlp_dim": 664,
            **_SANTA_BASE,
        },
        "santa-xxs": {
            "hidden_size": 384,
            "num_heads": 6,
            "head_size": 64,
            "num_layers": 6,
            "mlp_dim": 1000,
            **_SANTA_BASE,
        },
        "santa-xs": {
            "hidden_size": 512,
            "num_heads": 8,
            "head_size": 64,
            "num_layers": 8,
            "mlp_dim": 1328,
            **_SANTA_BASE,
        },
        # Wall-clock-optimal consumer-GPU Santa-Wide ladder (D/L ~ 85-105, d_qk=d_v=64)
        "santa-xxs-wide": {
            "hidden_size": 448,
            "num_heads": 7,
            "head_size": 64,
            "num_layers": 5,
            "mlp_dim": 944,
            **_SANTA_BASE,
        },
        "santa-xs-wide": {
            "hidden_size": 512,
            "num_heads": 8,
            "head_size": 64,
            "num_layers": 6,
            "mlp_dim": 1328,
            **_SANTA_BASE,
        },
        "santa-s-wide": {
            "hidden_size": 640,
            "num_heads": 10,
            "head_size": 64,
            "num_layers": 6,
            "mlp_dim": 1664,
            **_SANTA_BASE,
        },
        "santa-m-wide": {
            "hidden_size": 768,
            "num_heads": 12,
            "head_size": 64,
            "num_layers": 8,
            "mlp_dim": 1984,
            **_SANTA_BASE,
        },
        "santa-l-wide": {
            "hidden_size": 1024,
            "num_heads": 16,
            "head_size": 64,
            "num_layers": 8,
            "mlp_dim": 2624,
            **_SANTA_BASE,
        },
    }
