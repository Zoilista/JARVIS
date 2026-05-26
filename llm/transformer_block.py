"""
transformer_block.py
====================
Core building blocks for a GPT-style (decoder-only) Transformer.

Components:
    - FeedForward      : Position-wise two-layer MLP with GELU activation.
    - TransformerBlock : One full decoder layer — Pre-LN, MHA, FFN, residuals.

Architecture pattern (Pre-Layer Normalization — GPT-2 / PaLM style):

    x  →  LayerNorm  →  MultiHeadAttention  →  (+x)  →  LayerNorm  →  FeedForward  →  (+x)

Pre-LN is preferred over the original Post-LN (Vaswani et al.) because it
produces more stable gradients during training, especially at large depth.

References:
    - "Attention Is All You Need"       — Vaswani et al., 2017  (https://arxiv.org/abs/1706.03762)
    - "Language Models are Unsupervised Multitask Learners" — Radford et al., 2019 (GPT-2)
    - "On Layer Normalization in the Transformer Architecture" — Xiong et al., 2020
      (https://arxiv.org/abs/2002.04745)  ← formal proof that Pre-LN stabilises gradients
"""

from typing import Optional

import torch
import torch.nn as nn

from attention import MultiHeadAttention


# ──────────────────────────────────────────────────────────────────────────────
# 1. Position-wise Feed-Forward Network
# ──────────────────────────────────────────────────────────────────────────────

class FeedForward(nn.Module):
    """
    Position-wise Feed-Forward Network (FFN).

    Applies the same two-layer MLP independently to every position:

        FFN(x) = Dropout( GELU( x · W_1 + b_1 ) · W_2 + b_2 )

    The inner hidden dimension is expanded by a factor of 4, matching the
    ratio used in the original Transformer and all GPT variants:

        d_model  →  4 * d_model  →  d_model

    Activation:
        GELU (Gaussian Error Linear Unit) is used instead of ReLU because
        it is smoother near zero and empirically outperforms ReLU on language
        modelling tasks (Hendrycks & Gimpel, 2016).

    Args:
        d_model      (int):   Input and output dimensionality.
        dropout_rate (float): Dropout probability applied after the first
                              linear layer (regularises the hidden activations).
    """

    # Expansion factor — 4× is the de-facto standard across GPT/BERT/PaLM.
    _FFN_EXPANSION: int = 4

    def __init__(self, d_model: int, dropout_rate: float) -> None:
        super().__init__()

        d_ff: int = self._FFN_EXPANSION * d_model

        self.net = nn.Sequential(
            # Up-projection: d_model → d_ff
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            # Dropout on hidden activations for regularisation
            nn.Dropout(p=dropout_rate),
            # Down-projection: d_ff → d_model
            nn.Linear(d_ff, d_model),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x (torch.Tensor): Shape [batch, seq_len, d_model].

        Returns:
            torch.Tensor: Shape [batch, seq_len, d_model].
        """
        return self.net(x)


# ──────────────────────────────────────────────────────────────────────────────
# 2. Transformer Block  (one decoder layer)
# ──────────────────────────────────────────────────────────────────────────────

class TransformerBlock(nn.Module):
    """
    A single GPT-style (decoder-only) Transformer layer.

    Uses Pre-Layer Normalization — LayerNorm is applied to the input of each
    sub-layer, before the residual addition (not after, as in the original paper).

    Data flow:

        ┌─────────────────────────────────────────────────────────┐
        │  x  ──────────────────────────────────────────────(+)──►│
        │       │                                            ▲     │
        │       └─► LayerNorm ─► MultiHeadAttention ─► Dropout    │
        └─────────────────────────────────────────────────────────┘
        ┌─────────────────────────────────────────────────────────┐
        │  x  ──────────────────────────────────────────────(+)──►│
        │       │                                            ▲     │
        │       └─► LayerNorm ─► FeedForward        ─► Dropout    │
        └─────────────────────────────────────────────────────────┘

    The residual dropout (applied to the sub-layer output before addition)
    differs from the attention-weight dropout inside MultiHeadAttention —
    both are standard practice in GPT-2.

    Args:
        d_model      (int):   Model dimensionality.
        num_heads    (int):   Number of attention heads. Must divide d_model.
        dropout_rate (float): Dropout probability used in both sub-layers and
                              the residual paths.
    """

    def __init__(
        self,
        d_model:      int,
        num_heads:    int,
        dropout_rate: float,
    ) -> None:
        super().__init__()

        # ── Sub-layer 1: Masked Multi-Head Self-Attention ─────────────────────
        self.attn      = MultiHeadAttention(d_model, num_heads, dropout_rate)
        self.norm_attn = nn.LayerNorm(d_model)  # Pre-LN applied before attention

        # ── Sub-layer 2: Position-wise Feed-Forward Network ───────────────────
        self.ffn       = FeedForward(d_model, dropout_rate)
        self.norm_ffn  = nn.LayerNorm(d_model)  # Pre-LN applied before FFN

        # ── Residual dropout ──────────────────────────────────────────────────
        # Applied to each sub-layer's output before it is added to the residual.
        # Distinct from the dropout inside MHA (on attention weights).
        self.dropout = nn.Dropout(p=dropout_rate)

    def forward(
        self,
        x:    torch.Tensor,                   # [batch, seq_len, d_model]
        mask: Optional[torch.Tensor] = None,  # [batch, 1, seq_len, seq_len]
    ) -> torch.Tensor:
        """
        Args:
            x    (torch.Tensor):          Input tensor [batch, seq_len, d_model].
            mask (torch.Tensor | None):   Causal or padding mask passed directly
                                          to MultiHeadAttention. Shape must
                                          broadcast to [B, H, S, S].

        Returns:
            torch.Tensor: Output tensor [batch, seq_len, d_model].
        """
        # ── 1. Masked self-attention with Pre-LN + residual ───────────────────
        #
        #   attn_out, _ = MHA(norm(x), norm(x), norm(x), mask)
        #   x = x + dropout(attn_out)
        #
        # Query, Key, and Value all come from the same sequence (self-attention).
        # The returned attention weights are discarded here; they can be surfaced
        # at the model level if visualisation is needed.
        normed_x: torch.Tensor = self.norm_attn(x)
        attn_out, _ = self.attn(
            query=normed_x,
            key=normed_x,
            value=normed_x,
            mask=mask,
        )
        x = x + self.dropout(attn_out)   # Residual connection ①

        # ── 2. Feed-forward network with Pre-LN + residual ────────────────────
        #
        #   x = x + dropout(FFN(norm(x)))
        #
        x = x + self.dropout(self.ffn(self.norm_ffn(x)))   # Residual connection ②

        return x


# ──────────────────────────────────────────────────────────────────────────────
# Quick smoke-test  (run: python transformer_block.py)
# ──────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    torch.manual_seed(42)

    # Hyper-parameters
    BATCH      = 2
    SEQ_LEN    = 32
    D_MODEL    = 512
    NUM_HEADS  = 8
    DROP_RATE  = 0.1

    block = TransformerBlock(d_model=D_MODEL, num_heads=NUM_HEADS, dropout_rate=DROP_RATE)
    block.eval()

    x = torch.randn(BATCH, SEQ_LEN, D_MODEL)

    # Causal (lower-triangular) mask — no token can attend to future positions.
    causal_mask = torch.tril(torch.ones(SEQ_LEN, SEQ_LEN)).view(1, 1, SEQ_LEN, SEQ_LEN)

    with torch.no_grad():
        out = block(x, mask=causal_mask)

    # ── Parameter breakdown ───────────────────────────────────────────────────
    attn_params = sum(p.numel() for p in block.attn.parameters())
    ffn_params  = sum(p.numel() for p in block.ffn.parameters())
    ln_params   = sum(p.numel() for p in block.norm_attn.parameters()) \
                + sum(p.numel() for p in block.norm_ffn.parameters())
    total       = sum(p.numel() for p in block.parameters())

    print("=" * 60)
    print("  TransformerBlock smoke-test")
    print("=" * 60)
    print(f"  Input  shape  : {list(x.shape)}")
    print(f"  Output shape  : {list(out.shape)}  (expected [{BATCH}, {SEQ_LEN}, {D_MODEL}])")
    print(f"  Shape match   : {list(x.shape) == list(out.shape)}")
    print("-" * 60)
    print(f"  Attn params   : {attn_params:>10,}  (4 × d² = {4 * D_MODEL**2:,} + biases)")
    print(f"  FFN  params   : {ffn_params:>10,}  (2 × 4d² = {8 * D_MODEL**2:,} + biases)")
    print(f"  LN   params   : {ln_params:>10,}  (2 × 2d = {4 * D_MODEL:,})")
    print(f"  Total params  : {total:>10,}")
    print("-" * 60)
    # Confirm residual doesn't collapse to zero
    diff = (out - x).abs().mean().item()
    print(f"  Mean |out - x|: {diff:.6f}  (should be > 0 -- residual is active)")
    print("=" * 60)
