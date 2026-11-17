
"""
embeddings.py
=============
Foundation embedding layers for a custom LLM.

Components:
    - TokenEmbedding      : Learnable token embeddings, scaled by sqrt(d_model).
    - PositionalEncoding  : Fixed sinusoidal positional encodings.
    - InputWrapper        : Combines embeddings and positional encodings.

Reference:
    "Attention Is All You Need" — Vaswani et al., 2017
    https://arxiv.org/abs/1706.03762
"""

import math

import torch
import torch.nn as nn


# ============================================================
# VALIDATION
# ============================================================

def _validate_positive_integer(name: str, value: int) -> None:
    """Validate a positive integer parameter."""

    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer.")

    if value <= 0:
        raise ValueError(f"{name} must be greater than zero.")


def _validate_dropout_rate(dropout_rate: float) -> None:
    """Validate dropout probability."""

    if isinstance(dropout_rate, bool):
        raise TypeError("dropout_rate must be a number.")

    if not isinstance(dropout_rate, (int, float)):
        raise TypeError("dropout_rate must be a number.")

    if (
        not math.isfinite(dropout_rate)
        or not 0.0 <= dropout_rate < 1.0
    ):
        raise ValueError(
            "dropout_rate must be in the interval [0, 1)."
        )


# ============================================================
# 1. TOKEN EMBEDDING
# ============================================================

class TokenEmbedding(nn.Module):
    """
    Converts token indices into dense embedding vectors.

    Embeddings are scaled by sqrt(d_model).

    Args:
        vocab_size: Number of tokens in the vocabulary.
        d_model: Embedding dimensionality.
    """

    def __init__(
        self,
        vocab_size: int,
        d_model: int,
    ) -> None:
        super().__init__()

        _validate_positive_integer("vocab_size", vocab_size)
        _validate_positive_integer("d_model", d_model)

        self.vocab_size = vocab_size
        self.d_model = d_model

        self.embedding = nn.Embedding(
            num_embeddings=vocab_size,
            embedding_dim=d_model,
        )

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        """
        Args:
            token_ids: Integer tensor [batch, seq_len].

        Returns:
            Scaled embeddings [batch, seq_len, d_model].
        """

        if not isinstance(token_ids, torch.Tensor):
            raise TypeError("token_ids must be a torch.Tensor.")

        if token_ids.ndim != 2:
            raise ValueError(
                "token_ids must have shape [batch, seq_len]."
            )

        if token_ids.size(0) == 0 or token_ids.size(1) == 0:
            raise ValueError(
                "token_ids cannot have empty batch or sequence dimensions."
            )

        if token_ids.dtype not in (torch.int32, torch.int64):
            raise TypeError(
                "token_ids must have dtype torch.int32 or torch.int64."
            )

        if token_ids.device != self.embedding.weight.device:
            raise ValueError(
                "token_ids and embedding weights must be on the same device."
            )

        if torch.any(token_ids < 0) or torch.any(
            token_ids >= self.vocab_size
        ):
            raise ValueError(
                "token_ids contain indices outside the vocabulary."
            )

        return (
            self.embedding(token_ids)
            * math.sqrt(self.d_model)
        )


# ============================================================
# 2. POSITIONAL ENCODING
# ============================================================

class PositionalEncoding(nn.Module):
    """
    Fixed sinusoidal positional encodings.

    PE(pos, 2i)   = sin(pos / 10000^(2i / d_model))
    PE(pos, 2i+1) = cos(pos / 10000^(2i / d_model))

    The encoding matrix is registered as a buffer and is not
    updated by the optimizer.
    """

    def __init__(
        self,
        d_model: int,
        max_seq_len: int,
    ) -> None:
        super().__init__()

        _validate_positive_integer("d_model", d_model)
        _validate_positive_integer("max_seq_len", max_seq_len)

        self.d_model = d_model
        self.max_seq_len = max_seq_len

        position = torch.arange(
            max_seq_len,
            dtype=torch.float32,
        ).unsqueeze(1)

        div_term = torch.exp(
            torch.arange(
                0,
                d_model,
                2,
                dtype=torch.float32,
            )
            * (-math.log(10000.0) / d_model)
        )

        pe = torch.zeros(
            max_seq_len,
            d_model,
            dtype=torch.float32,
        )

        pe[:, 0::2] = torch.sin(
            position * div_term
        )

        pe[:, 1::2] = torch.cos(
            position * div_term[: pe[:, 1::2].shape[1]]
        )

        pe = pe.unsqueeze(0)

        self.register_buffer(
            "pe",
            pe,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input tensor [batch, seq_len, d_model].

        Returns:
            Positional encoding [1, seq_len, d_model].
        """

        if not isinstance(x, torch.Tensor):
            raise TypeError("x must be a torch.Tensor.")

        if x.ndim != 3:
            raise ValueError(
                "x must have shape [batch, seq_len, d_model]."
            )

        if x.size(0) == 0 or x.size(1) == 0:
            raise ValueError(
                "x cannot have empty batch or sequence dimensions."
            )

        if x.size(2) != self.d_model:
            raise ValueError(
                f"Expected embedding dimension {self.d_model}, "
                f"got {x.size(2)}."
            )

        if x.size(1) > self.max_seq_len:
            raise ValueError(
                f"Sequence length {x.size(1)} exceeds "
                f"maximum supported length {self.max_seq_len}."
            )

        if x.device != self.pe.device:
            raise ValueError(
                "Input and positional encoding must be on the same device."
            )

        return self.pe[:, :x.size(1), :]


# ============================================================
# 3. INPUT WRAPPER
# ============================================================

class InputWrapper(nn.Module):
    """
    Combines token embeddings, positional encodings and dropout.

    Output:
        [batch, seq_len, d_model]
    """

    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        max_seq_len: int,
        dropout_rate: float,
    ) -> None:
        super().__init__()

        _validate_positive_integer("vocab_size", vocab_size)
        _validate_positive_integer("d_model", d_model)
        _validate_positive_integer("max_seq_len", max_seq_len)
        _validate_dropout_rate(dropout_rate)

        self.vocab_size = vocab_size
        self.d_model = d_model
        self.max_seq_len = max_seq_len
        self.dropout_rate = float(dropout_rate)

        self.token_embedding = TokenEmbedding(
            vocab_size=vocab_size,
            d_model=d_model,
        )

        self.positional_encoding = PositionalEncoding(
            d_model=d_model,
            max_seq_len=max_seq_len,
        )

        self.dropout = nn.Dropout(
            p=self.dropout_rate,
        )

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        """
        Args:
            token_ids: Integer tensor [batch, seq_len].

        Returns:
            Input representations [batch, seq_len, d_model].
        """

        if not isinstance(token_ids, torch.Tensor):
            raise TypeError("token_ids must be a torch.Tensor.")

        if token_ids.ndim != 2:
            raise ValueError(
                "token_ids must have shape [batch, seq_len]."
            )

        if token_ids.size(1) > self.max_seq_len:
            raise ValueError(
                f"Sequence length {token_ids.size(1)} exceeds "
                f"maximum supported length {self.max_seq_len}."
            )

        token_embeddings = self.token_embedding(token_ids)

        positional_embeddings = self.positional_encoding(
            token_embeddings
        )

        return self.dropout(
            token_embeddings + positional_embeddings
        )


# ============================================================
# SMOKE TEST
# ============================================================

def run_smoke_tests() -> None:
    """Run basic embedding and validation tests."""

    print("=" * 60)
    print("JARVIS EMBEDDINGS SMOKE TEST")
    print("=" * 60)

    vocab_size = 16000
    d_model = 256
    max_seq_len = 256
    batch_size = 4
    seq_len = 128

    model = InputWrapper(
        vocab_size=vocab_size,
        d_model=d_model,
        max_seq_len=max_seq_len,
        dropout_rate=0.1,
    )

    model.eval()

    tokens = torch.randint(
        0,
        vocab_size,
        (batch_size, seq_len),
        dtype=torch.long,
    )

    with torch.no_grad():
        output = model(tokens)

    expected_shape = (
        batch_size,
        seq_len,
        d_model,
    )

    assert output.shape == expected_shape
    print("[1] Output shape:", list(output.shape))

    assert torch.isfinite(output).all()
    print("[2] Finite output: OK")

    # Positional encoding must not be a trainable parameter.
    parameter_names = {
        name for name, _ in model.named_parameters()
    }

    assert "positional_encoding.pe" not in parameter_names
    print("[3] Positional encoding is not trainable: OK")

    # Positional encoding must be included in state_dict.
    assert "positional_encoding.pe" in model.state_dict()
    print("[4] Positional encoding buffer: OK")

    # Odd dimensionality must also work.
    odd_model = InputWrapper(
        vocab_size=100,
        d_model=7,
        max_seq_len=16,
        dropout_rate=0.0,
    )

    odd_tokens = torch.randint(
        0,
        100,
        (2, 8),
    )

    odd_output = odd_model(odd_tokens)

    assert odd_output.shape == (2, 8, 7)
    print("[5] Odd d_model support: OK")

    # Maximum sequence length validation.
    try:
        model(torch.randint(0, vocab_size, (1, 257)))
        raise AssertionError("Expected sequence length validation error.")
    except ValueError:
        print("[6] Maximum sequence length validation: OK")

    # Invalid token index validation.
    try:
        model(torch.tensor([[vocab_size]]))
        raise AssertionError("Expected token index validation error.")
    except ValueError:
        print("[7] Vocabulary boundary validation: OK")

    # Invalid input shape validation.
    try:
        model(torch.randint(0, vocab_size, (8,)))
        raise AssertionError("Expected input shape validation error.")
    except ValueError:
        print("[8] Input shape validation: OK")

    # Gradient flow.
    training_model = InputWrapper(
        vocab_size=100,
        d_model=16,
        max_seq_len=16,
        dropout_rate=0.1,
    )

    training_model.train()

    training_tokens = torch.randint(
        0,
        100,
        (2, 8),
    )

    training_output = training_model(training_tokens)
    loss = training_output.square().mean()
    loss.backward()

    assert training_model.token_embedding.embedding.weight.grad is not None
    assert torch.isfinite(
        training_model.token_embedding.embedding.weight.grad
    ).all()

    assert training_model.positional_encoding.pe.grad is None

    print("[9] Token embedding gradient flow: OK")
    print("[10] Positional encoding remains fixed: OK")

    print("=" * 60)
    print("ALL EMBEDDINGS TESTS PASSED")
    print("=" * 60)


if __name__ == "__main__":
    run_smoke_tests()
