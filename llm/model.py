
"""
model.py
========
JarvisLM — A GPT-style causal language model built from scratch.

Architecture:
    Token IDs
       |
    InputWrapper
       |
    TransformerBlock x N
       |
    Final LayerNorm
       |
    LM Head
       |
    Vocabulary Logits

Features:
    - Decoder-only Transformer
    - Pre-Layer Normalization
    - Guaranteed causal attention masking
    - Padding mask support
    - Weight tying
    - GPT-2 style weight initialization
    - Residual projection scaling
"""

import math
from typing import Optional

import torch
import torch.nn as nn

from embeddings import InputWrapper
from transformer_block import TransformerBlock


class JarvisLM(nn.Module):
    """
    GPT-style decoder-only causal language model.
    """

    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        num_heads: int,
        num_layers: int,
        max_seq_len: int,
        dropout_rate: float,
    ) -> None:
        super().__init__()

        # Configuration validation
        integer_configs = {
            "vocab_size": vocab_size,
            "d_model": d_model,
            "num_heads": num_heads,
            "num_layers": num_layers,
            "max_seq_len": max_seq_len,
        }

        for name, value in integer_configs.items():
            if not isinstance(value, int) or isinstance(value, bool):
                raise TypeError(f"{name} must be an integer.")

            if value <= 0:
                raise ValueError(f"{name} must be positive.")

        if d_model % num_heads != 0:
            raise ValueError(
                "d_model must be divisible by num_heads."
            )

        if not isinstance(dropout_rate, (int, float)):
            raise TypeError("dropout_rate must be numeric.")

        if not 0.0 <= dropout_rate < 1.0:
            raise ValueError("dropout_rate must be in [0, 1).")

        # Model configuration
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.num_heads = num_heads
        self.num_layers = num_layers
        self.max_seq_len = max_seq_len
        self.dropout_rate = float(dropout_rate)

        # 1. Input pipeline
        self.input_wrapper = InputWrapper(
            vocab_size=vocab_size,
            d_model=d_model,
            max_seq_len=max_seq_len,
            dropout_rate=dropout_rate,
        )

        # 2. Transformer stack
        self.blocks = nn.ModuleList([
            TransformerBlock(
                d_model=d_model,
                num_heads=num_heads,
                dropout_rate=dropout_rate,
            )
            for _ in range(num_layers)
        ])

        # 3. Final normalization
        self.final_norm = nn.LayerNorm(d_model)

        # 4. Language model head
        self.lm_head = nn.Linear(
            d_model,
            vocab_size,
            bias=False,
        )

        # 5. Weight tying
        self.lm_head.weight = (
            self.input_wrapper.token_embedding.embedding.weight
        )

        # 6. Weight initialization
        self.apply(self._init_weights)

        # 7. Residual projection scaling
        self._scale_residual_projections()

    # ---------------------------------------------------------
    # Weight initialization
    # ---------------------------------------------------------

    def _init_weights(self, module: nn.Module) -> None:
        """
        GPT-2 style initialization.

        Linear and embedding weights:
            N(0, 0.02)

        Biases:
            Zero

        The tied LM head is skipped because its weight is shared
        with the token embedding.
        """

        std = 0.02

        if isinstance(module, nn.Linear):

            if module is self.lm_head:
                return

            nn.init.normal_(
                module.weight,
                mean=0.0,
                std=std,
            )

            if module.bias is not None:
                nn.init.zeros_(module.bias)

        elif isinstance(module, nn.Embedding):

            nn.init.normal_(
                module.weight,
                mean=0.0,
                std=std,
            )

    def _scale_residual_projections(self) -> None:
        """
        Scale residual branch output projections.

        Scaling factor:
            1 / sqrt(2 * num_layers)

        Applied to:
            1. Attention output projection
            2. FeedForward down projection
        """

        std = 0.02 / math.sqrt(2 * self.num_layers)

        with torch.no_grad():

            for block in self.blocks:

                nn.init.normal_(
                    block.attn.W_o.weight,
                    mean=0.0,
                    std=std,
                )

                nn.init.normal_(
                    block.ffn.net[3].weight,
                    mean=0.0,
                    std=std,
                )

    # ---------------------------------------------------------
    # Causal mask
    # ---------------------------------------------------------

    def _make_causal_mask(
        self,
        seq_len: int,
        device: torch.device,
    ) -> torch.Tensor:
        """
        Create a lower-triangular causal mask.

        Shape:
            [1, 1, seq_len, seq_len]

        True  = allowed
        False = masked
        """

        return torch.tril(
            torch.ones(
                seq_len,
                seq_len,
                device=device,
                dtype=torch.bool,
            )
        ).view(1, 1, seq_len, seq_len)

    def _combine_masks(
        self,
        mask: Optional[torch.Tensor],
        batch_size: int,
        seq_len: int,
        device: torch.device,
    ) -> torch.Tensor:
        """
        Combine the causal mask with an optional external mask.

        The causal restriction is always enforced.

        External mask convention:
            1 / True  = allowed
            0 / False = masked

        Supported broadcastable shapes include:
            [S, S]
            [1, 1, S, S]
            [B, 1, S, S]
            [B, 1, 1, S]

        Returns:
            Combined boolean mask [B, 1, S, S].
        """

        causal_mask = self._make_causal_mask(
            seq_len=seq_len,
            device=device,
        )

        if mask is None:
            return causal_mask

        if not isinstance(mask, torch.Tensor):
            raise TypeError("mask must be a torch.Tensor or None.")

        if mask.device != device:
            raise ValueError(
                "Attention mask and input tokens must share the same device."
            )

        if (
            mask.dtype != torch.bool
            and not mask.is_floating_point()
            and mask.dtype not in (
                torch.uint8,
                torch.int8,
                torch.int16,
                torch.int32,
                torch.int64,
            )
        ):
            raise TypeError(
                "Attention mask must have a boolean or numeric dtype."
            )

        if mask.is_floating_point() and not torch.isfinite(mask).all():
            raise ValueError(
                "Attention mask contains NaN or infinite values."
            )

        target_shape = (
            batch_size,
            1,
            seq_len,
            seq_len,
        )

        try:
            external_mask = torch.broadcast_to(
                mask != 0,
                target_shape,
            )
        except RuntimeError as exc:
            raise ValueError(
                f"Mask shape {tuple(mask.shape)} cannot broadcast to "
                f"{target_shape}."
            ) from exc

        # External masks can restrict attention further,
        # but cannot disable the causal restriction.
        combined_mask = causal_mask & external_mask

        return combined_mask

    # ---------------------------------------------------------
    # Parameter counting
    # ---------------------------------------------------------

    def count_parameters(self) -> int:
        """Return the number of trainable parameters."""

        return sum(
            parameter.numel()
            for parameter in self.parameters()
            if parameter.requires_grad
        )

    # ---------------------------------------------------------
    # Forward pass
    # ---------------------------------------------------------

    def forward(
        self,
        token_ids: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Forward pass.

        Args:
            token_ids:
                Token IDs with shape [batch, seq_len].

            mask:
                Optional padding or attention mask.
                The causal restriction is always applied.

        Returns:
            Logits with shape [batch, seq_len, vocab_size].
        """

        # Input validation
        if not isinstance(token_ids, torch.Tensor):
            raise TypeError("token_ids must be a torch.Tensor.")

        if token_ids.ndim != 2:
            raise ValueError(
                "token_ids must have shape [batch, seq_len]."
            )

        if token_ids.dtype != torch.long:
            raise TypeError(
                "token_ids must have dtype torch.long."
            )

        batch_size, seq_len = token_ids.shape

        if batch_size <= 0 or seq_len <= 0:
            raise ValueError(
                "Batch size and sequence length must be positive."
            )

        if seq_len > self.max_seq_len:
            raise ValueError(
                f"Sequence length {seq_len} exceeds "
                f"maximum context length {self.max_seq_len}."
            )

        embedding_weight = (
            self.input_wrapper.token_embedding.embedding.weight
        )

        if token_ids.device != embedding_weight.device:
            raise ValueError(
                "Input tokens and model must be on the same device."
            )

        if token_ids.min().item() < 0:
            raise ValueError("token_ids cannot contain negative values.")

        if token_ids.max().item() >= self.vocab_size:
            raise ValueError(
                f"Token ID exceeds vocabulary size {self.vocab_size}."
            )

        # 1. Always enforce causal masking.
        # External masks can only add further restrictions.
        attention_mask = self._combine_masks(
            mask=mask,
            batch_size=batch_size,
            seq_len=seq_len,
            device=token_ids.device,
        )

        # 2. Token embeddings + positional encoding
        x = self.input_wrapper(token_ids)

        # 3. Transformer blocks
        for block in self.blocks:
            x = block(x, mask=attention_mask)

        # 4. Final normalization
        x = self.final_norm(x)

        # 5. Vocabulary projection
        logits = self.lm_head(x)

        return logits


# ---------------------------------------------------------
# Smoke tests
# ---------------------------------------------------------

if __name__ == "__main__":

    torch.manual_seed(42)

    CFG = {
        "vocab_size": 1000,
        "d_model": 128,
        "num_heads": 4,
        "num_layers": 4,
        "max_seq_len": 128,
        "dropout_rate": 0.1,
    }

    model = JarvisLM(**CFG)
    model.eval()

    BATCH_SIZE = 2
    SEQ_LEN = 32

    token_ids = torch.randint(
        0,
        CFG["vocab_size"],
        (BATCH_SIZE, SEQ_LEN),
        dtype=torch.long,
    )

    print("=" * 60)
    print("JARVIS MODEL SMOKE TEST")
    print("=" * 60)

    # Test 1: Basic forward pass
    with torch.no_grad():
        logits = model(token_ids)

    expected_shape = (
        BATCH_SIZE,
        SEQ_LEN,
        CFG["vocab_size"],
    )

    assert logits.shape == expected_shape
    assert torch.isfinite(logits).all()

    print("[1] Forward pass and output shape: OK")

    # Test 2: Weight tying
    embedding_weight = (
        model.input_wrapper.token_embedding.embedding.weight
    )

    assert (
        model.lm_head.weight.data_ptr()
        == embedding_weight.data_ptr()
    )

    print("[2] Weight tying: OK")

    # Test 3: Causal mask
    causal_mask = model._make_causal_mask(
        SEQ_LEN,
        token_ids.device,
    )

    assert causal_mask.shape == (1, 1, SEQ_LEN, SEQ_LEN)

    assert torch.equal(
        causal_mask[0, 0],
        torch.tril(torch.ones(SEQ_LEN, SEQ_LEN, dtype=torch.bool)),
    )

    print("[3] Causal mask construction: OK")

    # Test 4: External mask cannot disable causal masking
    all_allowed_mask = torch.ones(
        BATCH_SIZE, 1, SEQ_LEN, SEQ_LEN,
        dtype=torch.bool,
    )

    combined_mask = model._combine_masks(
        all_allowed_mask,
        BATCH_SIZE,
        SEQ_LEN,
        token_ids.device,
    )

    assert torch.equal(
        combined_mask,
        causal_mask.expand(BATCH_SIZE, -1, -1, -1),
    )

    print("[4] External mask cannot bypass causal restriction: OK")

    # Test 5: Padding mask integration
    padding_mask = torch.ones(
        BATCH_SIZE, 1, 1, SEQ_LEN,
        dtype=torch.bool,
    )

    padding_mask[..., -3:] = False

    combined_padding_mask = model._combine_masks(
        padding_mask,
        BATCH_SIZE,
        SEQ_LEN,
        token_ids.device,
    )

    assert not combined_padding_mask[..., -3:].any()
    assert torch.equal(
        combined_padding_mask,
        causal_mask & padding_mask,
    )

    with torch.no_grad():
        padding_logits = model(token_ids, mask=padding_mask)

    assert padding_logits.shape == expected_shape
    assert torch.isfinite(padding_logits).all()

    print("[5] Padding mask integration: OK")

    # Test 6: Future-token independence
    # Changing a future token must not change earlier logits.
    altered_tokens = token_ids.clone()
    altered_tokens[:, -1] = (
        altered_tokens[:, -1] + 1
    ) % CFG["vocab_size"]

    with torch.no_grad():
        original_logits = model(token_ids)
        altered_logits = model(altered_tokens)

    assert torch.allclose(
        original_logits[:, :-1],
        altered_logits[:, :-1],
        atol=1e-6,
        rtol=1e-5,
    )

    print("[6] Future-token independence: OK")

    # Test 7: Gradient flow
    model.train()

    train_tokens = torch.randint(
        0,
        CFG["vocab_size"],
        (BATCH_SIZE, SEQ_LEN),
        dtype=torch.long,
    )

    train_logits = model(train_tokens)
    loss = train_logits.square().mean()
    loss.backward()

    assert model.input_wrapper.token_embedding.embedding.weight.grad is not None
    assert model.lm_head.weight.grad is not None

    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            assert parameter.grad is not None, (
                f"Missing gradient: {name}"
            )
            assert torch.isfinite(parameter.grad).all(), (
                f"Non-finite gradient: {name}"
            )

    print("[7] Gradient flow: OK")

    # Test 8: Invalid token ID
    invalid_tokens = token_ids.clone()
    invalid_tokens[0, 0] = CFG["vocab_size"]

    try:
        model.eval()
        with torch.no_grad():
            model(invalid_tokens)
    except ValueError:
        print("[8] Vocabulary boundary validation: OK")
    else:
        raise AssertionError("Invalid token ID was accepted.")

    # Test 9: Invalid sequence length
    too_long_tokens = torch.randint(
        0,
        CFG["vocab_size"],
        (1, CFG["max_seq_len"] + 1),
        dtype=torch.long,
    )

    try:
        with torch.no_grad():
            model(too_long_tokens)
    except ValueError:
        print("[9] Maximum sequence length validation: OK")
    else:
        raise AssertionError("Oversized sequence was accepted.")

    # Test 10: Invalid configuration
    try:
        JarvisLM(
            vocab_size=1000,
            d_model=128,
            num_heads=7,
            num_layers=2,
            max_seq_len=128,
            dropout_rate=0.1,
        )
    except ValueError:
        print("[10] Model configuration validation: OK")
    else:
        raise AssertionError("Invalid model configuration was accepted.")

    # Test 11: Parameter count and residual scale
    expected_std = 0.02 / math.sqrt(2 * model.num_layers)

    assert model.count_parameters() > 0

    print(f"[11] Trainable parameters: {model.count_parameters():,}")
    print(f"     Residual scale: {expected_std:.6f}")

    print("=" * 60)
    print("ALL MODEL TESTS PASSED")
    print("=" * 60)
