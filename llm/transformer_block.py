
"""
transformer_block.py
====================
Validated building blocks for a GPT-style decoder-only Transformer.

Components:
    - FeedForward
    - TransformerBlock

Architecture:
    Pre-LayerNorm + Multi-Head Self-Attention + Residual
    Pre-LayerNorm + Feed-Forward Network + Residual
"""

import torch
import torch.nn as nn

from typing import Optional

from attention import MultiHeadAttention


class FeedForward(nn.Module):
    """
    Position-wise Feed-Forward Network.

    Architecture:
        d_model -> 4 * d_model -> d_model

    Uses GELU activation and dropout.
    """

    _FFN_EXPANSION = 4

    def __init__(
        self,
        d_model: int,
        dropout_rate: float,
    ) -> None:
        super().__init__()

        if not isinstance(d_model, int) or isinstance(d_model, bool):
            raise TypeError("d_model must be an integer.")

        if d_model <= 0:
            raise ValueError("d_model must be positive.")

        if not isinstance(dropout_rate, (int, float)):
            raise TypeError("dropout_rate must be numeric.")

        if not 0.0 <= dropout_rate < 1.0:
            raise ValueError("dropout_rate must be in [0, 1).")

        d_ff = self._FFN_EXPANSION * d_model

        self.d_model = d_model
        self.d_ff = d_ff

        self.net = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(p=dropout_rate),
            nn.Linear(d_ff, d_model),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not isinstance(x, torch.Tensor):
            raise TypeError("Input must be a torch.Tensor.")

        if x.ndim != 3:
            raise ValueError(
                "Input must have shape [B, S, d_model]. "
                f"Received: {tuple(x.shape)}."
            )

        if not x.is_floating_point():
            raise TypeError("Input must have a floating-point dtype.")

        if any(size <= 0 for size in x.shape):
            raise ValueError("Input cannot contain empty dimensions.")

        if x.size(-1) != self.d_model:
            raise ValueError(
                f"Expected last dimension {self.d_model}, "
                f"received {x.size(-1)}."
            )

        if x.device != self.net[0].weight.device:
            raise ValueError("Input and FeedForward must share the same device.")

        if x.dtype != self.net[0].weight.dtype:
            raise ValueError(
                "Input dtype must match FeedForward parameter dtype."
            )

        return self.net(x)


class TransformerBlock(nn.Module):
    """
    One GPT-style Pre-LayerNorm Transformer decoder block.

    Data flow:

        x = x + Dropout(MHA(LN(x)))
        x = x + Dropout(FFN(LN(x)))

    The causal mask is supplied by the model and passed to attention.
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

        if d_model <= 0:
            raise ValueError("d_model must be positive.")

        if not isinstance(num_heads, int) or isinstance(num_heads, bool):
            raise TypeError("num_heads must be an integer.")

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

        # Pre-LN attention sub-layer
        self.attn = MultiHeadAttention(
            d_model=d_model,
            num_heads=num_heads,
            dropout_rate=dropout_rate,
        )

        self.norm_attn = nn.LayerNorm(d_model)

        # Pre-LN feed-forward sub-layer
        self.ffn = FeedForward(
            d_model=d_model,
            dropout_rate=dropout_rate,
        )

        self.norm_ffn = nn.LayerNorm(d_model)

        # Residual dropout
        self.dropout = nn.Dropout(p=dropout_rate)

    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            x:
                Input tensor [B, S, d_model].

            mask:
                Optional attention mask broadcastable to
                [B, H, S, S].

                1 / True  = allowed
                0 / False = masked

        Returns:
            Tensor with shape [B, S, d_model].
        """

        if not isinstance(x, torch.Tensor):
            raise TypeError("Input must be a torch.Tensor.")

        if x.ndim != 3:
            raise ValueError(
                "Input must have shape [B, S, d_model]. "
                f"Received: {tuple(x.shape)}."
            )

        if not x.is_floating_point():
            raise TypeError("Input must have a floating-point dtype.")

        if any(size <= 0 for size in x.shape):
            raise ValueError("Input cannot contain empty dimensions.")

        if x.size(-1) != self.d_model:
            raise ValueError(
                f"Expected last dimension {self.d_model}, "
                f"received {x.size(-1)}."
            )

        if x.device != self.norm_attn.weight.device:
            raise ValueError(
                "Input and TransformerBlock must share the same device."
            )

        if x.dtype != self.norm_attn.weight.dtype:
            raise ValueError(
                "Input dtype must match TransformerBlock parameter dtype."
            )

        # 1. Pre-LN Multi-Head Self-Attention
        normed_x = self.norm_attn(x)

        attn_out, _ = self.attn(
            query=normed_x,
            key=normed_x,
            value=normed_x,
            mask=mask,
        )

        # 2. First residual connection
        x = x + self.dropout(attn_out)

        # 3. Pre-LN Feed-Forward Network
        ffn_out = self.ffn(self.norm_ffn(x))

        # 4. Second residual connection
        x = x + self.dropout(ffn_out)

        return x


if __name__ == "__main__":
    torch.manual_seed(42)

    print("=" * 60)
    print("JARVIS TRANSFORMER BLOCK SMOKE TEST")
    print("=" * 60)

    BATCH = 2
    SEQ_LEN = 32
    D_MODEL = 256
    NUM_HEADS = 4
    DROP_RATE = 0.1

    block = TransformerBlock(
        d_model=D_MODEL,
        num_heads=NUM_HEADS,
        dropout_rate=DROP_RATE,
    )

    block.eval()

    x = torch.randn(BATCH, SEQ_LEN, D_MODEL)

    # Test 1: Basic forward pass
    with torch.no_grad():
        output = block(x)

    assert output.shape == x.shape
    assert torch.isfinite(output).all()

    print("[1] Forward pass and output shape: OK")

    # Test 2: Causal mask
    causal_mask = torch.tril(
        torch.ones(SEQ_LEN, SEQ_LEN, dtype=torch.bool)
    ).view(1, 1, SEQ_LEN, SEQ_LEN)

    with torch.no_grad():
        causal_output = block(x, mask=causal_mask)

    assert causal_output.shape == x.shape
    assert torch.isfinite(causal_output).all()

    print("[2] Causal mask integration: OK")

    # Test 3: Padding mask
    padding_mask = torch.ones(
        BATCH, 1, 1, SEQ_LEN,
        dtype=torch.bool,
    )

    padding_mask[..., -3:] = False

    with torch.no_grad():
        padding_output = block(x, mask=padding_mask)

    assert padding_output.shape == x.shape
    assert torch.isfinite(padding_output).all()

    print("[3] Padding mask integration: OK")

    # Test 4: Residual connections are active
    difference = (output - x).abs().mean().item()

    assert difference > 0.0

    print(f"[4] Residual connections: OK (mean difference: {difference:.6f})")

    # Test 5: FeedForward dimensions
    ffn = FeedForward(D_MODEL, DROP_RATE)

    with torch.no_grad():
        ffn_output = ffn(x)

    assert ffn_output.shape == x.shape

    print("[5] FeedForward output shape: OK")

    # Test 6: Gradient flow
    block.train()

    grad_input = torch.randn(
        BATCH,
        SEQ_LEN,
        D_MODEL,
        requires_grad=True,
    )

    grad_output = block(grad_input)
    loss = grad_output.square().mean()
    loss.backward()

    assert grad_input.grad is not None
    assert torch.isfinite(grad_input.grad).all()

    for name, parameter in block.named_parameters():
        assert parameter.grad is not None, (
            f"Missing gradient: {name}"
        )
        assert torch.isfinite(parameter.grad).all(), (
            f"Non-finite gradient: {name}"
        )

    print("[6] Gradient flow through all parameters: OK")

    # Test 7: Training and evaluation modes
    block.train()
    assert block.training

    block.eval()
    assert not block.training

    print("[7] Train/eval mode switching: OK")

    # Test 8: Invalid input dimensions
    try:
        block(torch.randn(BATCH, SEQ_LEN, D_MODEL + 1))
    except ValueError:
        print("[8] Input dimension validation: OK")
    else:
        raise AssertionError("Invalid input dimensions were accepted.")

    # Test 9: Invalid model configuration
    try:
        TransformerBlock(
            d_model=256,
            num_heads=7,
            dropout_rate=0.1,
        )
    except ValueError:
        print("[9] Model configuration validation: OK")
    else:
        raise AssertionError("Invalid model configuration was accepted.")

    # Test 10: Parameter breakdown
    attn_params = sum(
        p.numel() for p in block.attn.parameters()
    )

    ffn_params = sum(
        p.numel() for p in block.ffn.parameters()
    )

    ln_params = (
        sum(p.numel() for p in block.norm_attn.parameters())
        + sum(p.numel() for p in block.norm_ffn.parameters())
    )

    total_params = sum(
        p.numel() for p in block.parameters()
    )

    assert total_params == attn_params + ffn_params + ln_params

    expected_params = 12 * D_MODEL**2 + 13 * D_MODEL

    assert total_params == expected_params

    print(f"[10] Attention parameters: {attn_params:,}")
    print(f"     FeedForward parameters: {ffn_params:,}")
    print(f"     LayerNorm parameters: {ln_params:,}")
    print(f"     Total parameters: {total_params:,}")

    print("=" * 60)
    print("ALL TRANSFORMER BLOCK TESTS PASSED")
    print("=" * 60)
