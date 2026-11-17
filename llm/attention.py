
"""
attention.py
============
Validated Multi-Head Attention for JARVIS.

Components:
    - scaled_dot_product_attention
    - MultiHeadAttention

Reference:
    "Attention Is All You Need" — Vaswani et al., 2017
    https://arxiv.org/abs/1706.03762
"""

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


def _validate_attention_inputs(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    mask: Optional[torch.Tensor],
) -> None:
    """Validate tensors used by scaled dot-product attention."""

    tensors = {"query": query, "key": key, "value": value}

    for name, tensor in tensors.items():
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(f"{name} must be a torch.Tensor.")

        if tensor.ndim != 4:
            raise ValueError(
                f"{name} must have 4 dimensions [B, H, S, D]. "
                f"Received shape: {tuple(tensor.shape)}."
            )

        if not tensor.is_floating_point():
            raise TypeError(f"{name} must have a floating-point dtype.")

        if any(size <= 0 for size in tensor.shape):
            raise ValueError(f"{name} cannot contain empty dimensions.")

    if query.shape[:2] != key.shape[:2]:
        raise ValueError("Query and key batch/head dimensions must match.")

    if key.shape[:2] != value.shape[:2]:
        raise ValueError("Key and value batch/head dimensions must match.")

    if query.size(-1) != key.size(-1):
        raise ValueError("Query and key head dimensions must match.")

    if key.size(-2) != value.size(-2):
        raise ValueError("Key and value sequence lengths must match.")

    if query.device != key.device or key.device != value.device:
        raise ValueError("Query, key and value must be on the same device.")

    if query.dtype != key.dtype or key.dtype != value.dtype:
        raise ValueError("Query, key and value must have the same dtype.")

    if mask is not None:
        if not isinstance(mask, torch.Tensor):
            raise TypeError("mask must be a torch.Tensor or None.")

        if mask.device != query.device:
            raise ValueError("Mask must be on the same device as query.")

        if mask.dtype != torch.bool and not mask.is_floating_point() and not mask.dtype in (
            torch.uint8,
            torch.int8,
            torch.int16,
            torch.int32,
            torch.int64,
        ):
            raise TypeError("Mask must have a boolean or numeric dtype.")

        if mask.is_floating_point() and not torch.isfinite(mask).all():
            raise ValueError("Mask contains NaN or infinite values.")

        target_shape = (
            query.size(0),
            query.size(1),
            query.size(-2),
            key.size(-2),
        )

        try:
            torch.broadcast_shapes(mask.shape, target_shape)
        except RuntimeError as exc:
            raise ValueError(
                f"Mask shape {tuple(mask.shape)} cannot broadcast to "
                f"attention shape {target_shape}."
            ) from exc


def scaled_dot_product_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    mask: Optional[torch.Tensor] = None,
    dropout: Optional[nn.Dropout] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Computes scaled dot-product attention.

    Attention(Q, K, V) = softmax(QK^T / sqrt(d_k)) V

    Shapes:
        query:   [B, H, S_q, D_k]
        key:     [B, H, S_k, D_k]
        value:   [B, H, S_k, D_v]
        mask:    Broadcastable to [B, H, S_q, S_k]
        context: [B, H, S_q, D_v]
        weights: [B, H, S_q, S_k]

    Mask convention:
        1 / True  = allowed position
        0 / False = masked position
    """

    _validate_attention_inputs(query, key, value, mask)

    if dropout is not None and not isinstance(dropout, nn.Dropout):
        raise TypeError("dropout must be nn.Dropout or None.")

    d_k = query.size(-1)

    scores = torch.matmul(
        query,
        key.transpose(-2, -1),
    ) / math.sqrt(d_k)

    if mask is not None:
        allowed = mask != 0

        # Expand mask to the complete attention score shape.
        allowed = torch.broadcast_to(allowed, scores.shape)

        # Every query position must have at least one allowed key.
        if not allowed.any(dim=-1).all():
            raise ValueError(
                "Attention mask contains a fully masked query position."
            )

        scores = scores.masked_fill(~allowed, float("-inf"))

    attn_weights = F.softmax(scores, dim=-1)

    if not torch.isfinite(attn_weights).all():
        raise FloatingPointError(
            "Attention weights contain NaN or infinite values."
        )

    if dropout is not None:
        attn_weights = dropout(attn_weights)

    context = torch.matmul(attn_weights, value)

    return context, attn_weights


class MultiHeadAttention(nn.Module):
    """
    Multi-Head Attention.

    Projects query, key and value into multiple heads, performs
    scaled dot-product attention, then merges the heads.

    Args:
        d_model: Model dimensionality.
        num_heads: Number of attention heads.
        dropout_rate: Attention dropout probability.
    """

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        dropout_rate: float,
    ) -> None:
        super().__init__()

        if not isinstance(d_model, int) or isinstance(d_model, bool):
            raise TypeError("d_model must be an integer.")

        if not isinstance(num_heads, int) or isinstance(num_heads, bool):
            raise TypeError("num_heads must be an integer.")

        if d_model <= 0:
            raise ValueError("d_model must be positive.")

        if num_heads <= 0:
            raise ValueError("num_heads must be positive.")

        if d_model % num_heads != 0:
            raise ValueError(
                f"d_model ({d_model}) must be divisible by "
                f"num_heads ({num_heads})."
            )

        if not isinstance(dropout_rate, (int, float)):
            raise TypeError("dropout_rate must be numeric.")

        if not 0.0 <= dropout_rate < 1.0:
            raise ValueError("dropout_rate must be in [0, 1).")

        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads

        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)

        self.dropout = nn.Dropout(p=dropout_rate)

    def _split_heads(self, x: torch.Tensor) -> torch.Tensor:
        """
        [B, S, d_model] -> [B, H, S, d_k]
        """

        batch, seq_len, _ = x.shape

        return (
            x.reshape(batch, seq_len, self.num_heads, self.d_k)
            .transpose(1, 2)
        )

    def _merge_heads(self, x: torch.Tensor) -> torch.Tensor:
        """
        [B, H, S, d_k] -> [B, S, d_model]
        """

        batch, _, seq_len, _ = x.shape

        return (
            x.transpose(1, 2)
            .contiguous()
            .reshape(batch, seq_len, self.d_model)
        )

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            query: [B, S_q, d_model]
            key:   [B, S_k, d_model]
            value: [B, S_k, d_model]
            mask:  Optional broadcastable attention mask.

        Returns:
            output:  [B, S_q, d_model]
            weights: [B, H, S_q, S_k]
        """

        inputs = {
            "query": query,
            "key": key,
            "value": value,
        }

        for name, tensor in inputs.items():
            if not isinstance(tensor, torch.Tensor):
                raise TypeError(f"{name} must be a torch.Tensor.")

            if tensor.ndim != 3:
                raise ValueError(
                    f"{name} must have shape [B, S, d_model]. "
                    f"Received: {tuple(tensor.shape)}."
                )

            if not tensor.is_floating_point():
                raise TypeError(f"{name} must have a floating-point dtype.")

            if any(size <= 0 for size in tensor.shape):
                raise ValueError(f"{name} cannot contain empty dimensions.")

            if tensor.size(-1) != self.d_model:
                raise ValueError(
                    f"{name} last dimension must be {self.d_model}, "
                    f"received {tensor.size(-1)}."
                )

        if query.size(0) != key.size(0) or key.size(0) != value.size(0):
            raise ValueError("Query, key and value batch sizes must match.")

        if key.size(1) != value.size(1):
            raise ValueError("Key and value sequence lengths must match.")

        if query.device != key.device or key.device != value.device:
            raise ValueError("Query, key and value must share the same device.")

        if query.dtype != key.dtype or key.dtype != value.dtype:
            raise ValueError("Query, key and value must share the same dtype.")

        if query.device != self.W_q.weight.device:
            raise ValueError(
                "Input tensors and attention module must be on the same device."
            )

        if query.dtype != self.W_q.weight.dtype:
            raise ValueError(
                "Input dtype must match the attention module's parameter dtype."
            )

        # 1. Linear projections
        Q = self.W_q(query)
        K = self.W_k(key)
        V = self.W_v(value)

        # 2. Split into attention heads
        Q = self._split_heads(Q)
        K = self._split_heads(K)
        V = self._split_heads(V)

        # 3. Scaled dot-product attention
        context, attn_weights = scaled_dot_product_attention(
            Q,
            K,
            V,
            mask,
            self.dropout,
        )

        # 4. Merge heads
        context = self._merge_heads(context)

        # 5. Output projection
        output = self.W_o(context)

        return output, attn_weights


if __name__ == "__main__":
    torch.manual_seed(42)

    print("=" * 60)
    print("JARVIS ATTENTION SMOKE TEST")
    print("=" * 60)

    BATCH = 2
    SEQ_LEN = 16
    D_MODEL = 256
    NUM_HEADS = 4
    DROP_RATE = 0.1

    mha = MultiHeadAttention(
        d_model=D_MODEL,
        num_heads=NUM_HEADS,
        dropout_rate=DROP_RATE,
    )

    mha.eval()

    x = torch.randn(BATCH, SEQ_LEN, D_MODEL)

    # Test 1: Basic self-attention
    with torch.no_grad():
        output, weights = mha(x, x, x)

    assert output.shape == (BATCH, SEQ_LEN, D_MODEL)
    assert weights.shape == (BATCH, NUM_HEADS, SEQ_LEN, SEQ_LEN)
    assert torch.isfinite(output).all()
    assert torch.isfinite(weights).all()

    print("[1] Self-attention shapes and finite values: OK")

    # Test 2: Causal mask
    causal_mask = torch.tril(
        torch.ones(SEQ_LEN, SEQ_LEN, dtype=torch.bool)
    ).view(1, 1, SEQ_LEN, SEQ_LEN)

    with torch.no_grad():
        _, causal_weights = mha(x, x, x, causal_mask)

    upper_triangle = torch.triu(
        causal_weights,
        diagonal=1,
    )

    assert upper_triangle.abs().max().item() < 1e-6

    print("[2] Causal mask: OK")

    # Test 3: Padding mask
    padding_mask = torch.ones(
        BATCH, 1, 1, SEQ_LEN,
        dtype=torch.bool,
    )

    padding_mask[:, :, :, -3:] = False

    with torch.no_grad():
        _, padding_weights = mha(x, x, x, padding_mask)

    assert padding_weights[..., -3:].abs().max().item() < 1e-6

    print("[3] Padding mask: OK")

    # Test 4: Cross-attention with different sequence lengths
    query = torch.randn(BATCH, 8, D_MODEL)
    key = torch.randn(BATCH, 12, D_MODEL)
    value = torch.randn(BATCH, 12, D_MODEL)

    with torch.no_grad():
        cross_output, cross_weights = mha(query, key, value)

    assert cross_output.shape == (BATCH, 8, D_MODEL)
    assert cross_weights.shape == (BATCH, NUM_HEADS, 8, 12)

    print("[4] Cross-attention: OK")

    # Test 5: Gradient flow
    mha.train()
    grad_input = torch.randn(
        BATCH, SEQ_LEN, D_MODEL,
        requires_grad=True,
    )

    grad_output, _ = mha(
        grad_input,
        grad_input,
        grad_input,
    )

    loss = grad_output.square().mean()
    loss.backward()

    assert grad_input.grad is not None
    assert torch.isfinite(grad_input.grad).all()
    assert mha.W_q.weight.grad is not None
    assert mha.W_k.weight.grad is not None
    assert mha.W_v.weight.grad is not None
    assert mha.W_o.weight.grad is not None

    print("[5] Gradient flow: OK")

    # Test 6: Invalid fully masked row
    invalid_mask = torch.zeros(
        1, 1, SEQ_LEN, SEQ_LEN,
        dtype=torch.bool,
    )

    try:
        with torch.no_grad():
            mha(x, x, x, invalid_mask)
    except ValueError:
        print("[6] Fully masked row validation: OK")
    else:
        raise AssertionError("Fully masked attention row was not rejected.")

    # Test 7: Invalid dimensions
    try:
        MultiHeadAttention(
            d_model=256,
            num_heads=7,
            dropout_rate=0.1,
        )
    except ValueError:
        print("[7] Head dimension validation: OK")
    else:
        raise AssertionError("Invalid head dimensions were accepted.")

    # Test 8: Invalid dropout
    try:
        MultiHeadAttention(
            d_model=256,
            num_heads=4,
            dropout_rate=1.0,
        )
    except ValueError:
        print("[8] Dropout validation: OK")
    else:
        raise AssertionError("Invalid dropout rate was accepted.")

    # Test 9: Attention weights sum to one in evaluation mode
    mha.eval()

    with torch.no_grad():
        _, normalized_weights = mha(x, x, x, causal_mask)

    row_sums = normalized_weights.sum(dim=-1)

    assert torch.allclose(
        row_sums,
        torch.ones_like(row_sums),
        atol=1e-6,
    )

    print("[9] Attention weight normalization: OK")

    # Test 10: Parameter count
    total_params = sum(
        parameter.numel()
        for parameter in mha.parameters()
    )

    expected_params = 4 * D_MODEL * D_MODEL + 4 * D_MODEL

    assert total_params == expected_params

    print(f"[10] Parameter count: {total_params:,} — OK")

    print("=" * 60)
    print("ALL ATTENTION TESTS PASSED")
    print("=" * 60)
