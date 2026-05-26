"""
attention.py
============
Multi-Head Attention for a custom LLM.

Components:
    - scaled_dot_product_attention : Pure function — the core attention operation.
    - MultiHeadAttention           : Full multi-head attention module with
                                     Q/K/V projections, head splitting,
                                     and an output projection.

Reference:
    "Attention Is All You Need" — Vaswani et al., 2017
    https://arxiv.org/abs/1706.03762  (§3.2)
"""

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


# ──────────────────────────────────────────────────────────────────────────────
# Helper — Scaled Dot-Product Attention
# ──────────────────────────────────────────────────────────────────────────────

def scaled_dot_product_attention(
    query:   torch.Tensor,               # [batch, heads, seq_q, d_k]
    key:     torch.Tensor,               # [batch, heads, seq_k, d_k]
    value:   torch.Tensor,               # [batch, heads, seq_k, d_v]
    mask:    Optional[torch.Tensor],     # [batch, 1, seq_q, seq_k]  or None
    dropout: Optional[nn.Dropout],
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Computes scaled dot-product attention:

        Attention(Q, K, V) = softmax( QK^T / sqrt(d_k) ) · V

    Args:
        query   : Query tensor.
        key     : Key tensor.
        value   : Value tensor.
        mask    : Boolean/float mask. Positions where mask == 0 (or False) are
                  filled with -1e9 before softmax, effectively zeroing them out.
        dropout : Optional dropout applied to the attention weights.

    Returns:
        context  : Weighted sum of values, shape [batch, heads, seq_q, d_v].
        attn_w   : Attention weight matrix, shape [batch, heads, seq_q, seq_k].
                   Useful for visualisation and interpretability.
    """
    d_k: int = query.size(-1)

    # ── 1. Raw attention scores: QK^T / sqrt(d_k) ────────────────────────────
    # query: [B, H, S_q, d_k]  ·  key^T: [B, H, d_k, S_k]
    # scores: [B, H, S_q, S_k]
    scale: float = math.sqrt(d_k)
    scores: torch.Tensor = torch.matmul(query, key.transpose(-2, -1)) / scale

    # ── 2. Apply mask (if provided) ───────────────────────────────────────────
    # Mask shape must broadcast to [B, H, S_q, S_k].
    # Positions where mask == 0 are set to -1e9 so softmax drives them to ≈ 0.
    if mask is not None:
        scores = scores.masked_fill(mask == 0, -1e9)

    # ── 3. Softmax over the key dimension → attention weights ─────────────────
    attn_w: torch.Tensor = F.softmax(scores, dim=-1)  # [B, H, S_q, S_k]

    # ── 4. Optional dropout on attention weights ──────────────────────────────
    if dropout is not None:
        attn_w = dropout(attn_w)

    # ── 5. Weighted sum of values ─────────────────────────────────────────────
    # [B, H, S_q, S_k]  ·  [B, H, S_k, d_v]  →  [B, H, S_q, d_v]
    context: torch.Tensor = torch.matmul(attn_w, value)

    return context, attn_w


# ──────────────────────────────────────────────────────────────────────────────
# Multi-Head Attention
# ──────────────────────────────────────────────────────────────────────────────

class MultiHeadAttention(nn.Module):
    """
    Multi-Head Attention module.

    Projects Q, K, V into `num_heads` subspaces of dimension d_k = d_model // num_heads,
    runs scaled dot-product attention in parallel across all heads, then
    concatenates and re-projects the results.

        MultiHead(Q, K, V) = Concat(head_1, ..., head_h) · W_o
        where head_i = Attention(Q·W_q_i, K·W_k_i, V·W_v_i)

    The four weight matrices W_q, W_k, W_v, W_o are each nn.Linear layers.
    Biases are included by default (standard practice).

    Args:
        d_model      (int):   Model / embedding dimensionality.
                              Must be divisible by num_heads.
        num_heads    (int):   Number of parallel attention heads.
        dropout_rate (float): Dropout probability applied to attention weights.
    """

    def __init__(
        self,
        d_model:      int,
        num_heads:    int,
        dropout_rate: float,
    ) -> None:
        super().__init__()

        assert d_model % num_heads == 0, (
            f"d_model ({d_model}) must be divisible by num_heads ({num_heads})."
        )

        self.d_model:   int = d_model
        self.num_heads: int = num_heads

        # Dimension of each head's query / key / value subspace
        self.d_k: int = d_model // num_heads

        # ── Linear projections for Q, K, V ───────────────────────────────────
        # Each maps [*, d_model] → [*, d_model]; the per-head split happens
        # after projection by reshaping the last dimension.
        self.W_q = nn.Linear(d_model, d_model)   # Query projection
        self.W_k = nn.Linear(d_model, d_model)   # Key   projection
        self.W_v = nn.Linear(d_model, d_model)   # Value projection

        # ── Output projection ─────────────────────────────────────────────────
        # After concatenating all heads ([*, d_model]) → [*, d_model]
        self.W_o = nn.Linear(d_model, d_model)

        # ── Attention dropout ─────────────────────────────────────────────────
        self.dropout = nn.Dropout(p=dropout_rate)

    # ── Private helpers ───────────────────────────────────────────────────────

    def _split_heads(self, x: torch.Tensor) -> torch.Tensor:
        """
        Reshape a projected tensor from [batch, seq, d_model]
        into              [batch, num_heads, seq, d_k].

        Strategy:
            1. view  →  [batch, seq, num_heads, d_k]
            2. transpose(1, 2)  →  [batch, num_heads, seq, d_k]

        This avoids any data copies; view + transpose are zero-copy ops.
        """
        batch, seq, _ = x.size()
        return (
            x.view(batch, seq, self.num_heads, self.d_k)
             .transpose(1, 2)                              # [B, H, S, d_k]
        )

    def _merge_heads(self, x: torch.Tensor) -> torch.Tensor:
        """
        Inverse of _split_heads — reassemble heads back into [batch, seq, d_model].

            [batch, num_heads, seq, d_k]
            → transpose → [batch, seq, num_heads, d_k]
            → contiguous + view → [batch, seq, d_model]

        contiguous() is required before view() because transpose creates a
        non-contiguous tensor.
        """
        batch, _, seq, _ = x.size()
        return (
            x.transpose(1, 2)                             # [B, S, H, d_k]
             .contiguous()
             .view(batch, seq, self.d_model)              # [B, S, d_model]
        )

    # ── Forward ───────────────────────────────────────────────────────────────

    def forward(
        self,
        query: torch.Tensor,               # [batch, seq_q, d_model]
        key:   torch.Tensor,               # [batch, seq_k, d_model]
        value: torch.Tensor,               # [batch, seq_k, d_model]
        mask:  Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            query : Query tensor.  For self-attention, pass the same tensor
                    for query, key, and value.
            key   : Key tensor.
            value : Value tensor.
            mask  : Optional mask of shape [batch, 1, seq_q, seq_k].
                    - For padding masks:  0 where token is <PAD>, 1 elsewhere.
                    - For causal masks:   lower-triangular matrix of 1s.
                    Masked positions receive a score of -1e9 before softmax.

        Returns:
            output  : Attended output, shape [batch, seq_q, d_model].
            attn_w  : Attention weights,  shape [batch, num_heads, seq_q, seq_k].
                      Returned for optional inspection / visualisation.
        """
        # ── 1. Linear projections ─────────────────────────────────────────────
        # All three remain [batch, seq, d_model] at this point.
        Q: torch.Tensor = self.W_q(query)
        K: torch.Tensor = self.W_k(key)
        V: torch.Tensor = self.W_v(value)

        # ── 2. Split into multiple heads ──────────────────────────────────────
        # Each becomes [batch, num_heads, seq, d_k]
        Q = self._split_heads(Q)
        K = self._split_heads(K)
        V = self._split_heads(V)

        # ── 3. Scaled dot-product attention (parallelised across all heads) ───
        # context : [batch, num_heads, seq_q, d_k]
        # attn_w  : [batch, num_heads, seq_q, seq_k]
        context, attn_w = scaled_dot_product_attention(Q, K, V, mask, self.dropout)

        # ── 4. Concatenate heads ──────────────────────────────────────────────
        # [batch, num_heads, seq_q, d_k]  →  [batch, seq_q, d_model]
        context = self._merge_heads(context)

        # ── 5. Final output projection ────────────────────────────────────────
        # [batch, seq_q, d_model]  →  [batch, seq_q, d_model]
        output: torch.Tensor = self.W_o(context)

        return output, attn_w


# ──────────────────────────────────────────────────────────────────────────────
# Quick smoke-test  (run: python attention.py)
# ──────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    torch.manual_seed(0)

    # Hyper-parameters
    BATCH      = 2
    SEQ_LEN    = 16
    D_MODEL    = 512
    NUM_HEADS  = 8
    DROP_RATE  = 0.1

    mha = MultiHeadAttention(d_model=D_MODEL, num_heads=NUM_HEADS, dropout_rate=DROP_RATE)
    mha.eval()

    # Dummy input (self-attention: Q = K = V)
    x = torch.randn(BATCH, SEQ_LEN, D_MODEL)

    # ── Causal (lower-triangular) mask ────────────────────────────────────────
    # Shape [1, 1, SEQ_LEN, SEQ_LEN] — broadcastable over batch and heads.
    causal_mask = torch.tril(torch.ones(SEQ_LEN, SEQ_LEN)).view(1, 1, SEQ_LEN, SEQ_LEN)

    with torch.no_grad():
        output, attn_w = mha(query=x, key=x, value=x, mask=causal_mask)

    print("=" * 60)
    print("  MultiHeadAttention smoke-test")
    print("=" * 60)
    print(f"  Input  shape  : {list(x.shape)}")
    print(f"  Output shape  : {list(output.shape)}  (expected [{BATCH}, {SEQ_LEN}, {D_MODEL}])")
    print(f"  Attn-W shape  : {list(attn_w.shape)}  (expected [{BATCH}, {NUM_HEADS}, {SEQ_LEN}, {SEQ_LEN}])")
    print("-" * 60)
    # The upper triangle of attn_w should be ~0 with a causal mask
    upper_tri_sum = attn_w[0, 0].triu(diagonal=1).sum().item()
    print(f"  Causal mask check (upper-tri attn sum ~= 0): {upper_tri_sum:.6f}")
    print("-" * 60)
    total_params = sum(p.numel() for p in mha.parameters())
    print(f"  Total parameters : {total_params:,}")
    print(f"  (4 × d_model² = 4 × {D_MODEL}² = {4 * D_MODEL**2:,}  ✓)")
    print("=" * 60)
