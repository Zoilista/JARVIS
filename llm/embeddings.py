"""
embeddings.py
=============
Foundation embedding layers for a custom LLM.

Components:
    - TokenEmbedding      : Learnable token embeddings, scaled by sqrt(d_model).
    - PositionalEncoding  : Fixed sinusoidal positional encodings (Vaswani et al., 2017).
    - InputWrapper        : Combines both and applies dropout. Entry point for the model input pipeline.

Reference:
    "Attention Is All You Need" — Vaswani et al., 2017
    https://arxiv.org/abs/1706.03762
"""

import math
import torch
import torch.nn as nn


# ──────────────────────────────────────────────────────────────────────────────
# 1. Token Embedding
# ──────────────────────────────────────────────────────────────────────────────

class TokenEmbedding(nn.Module):
    """
    Converts token indices into dense embedding vectors, scaled by sqrt(d_model).

    Scaling by sqrt(d_model) prevents the positional encodings from being
    drowned out by large embedding values, as described in the original
    Transformer paper.

    Args:
        vocab_size (int): Total number of tokens in the vocabulary.
        d_model    (int): Dimensionality of the embedding space.
    """

    def __init__(self, vocab_size: int, d_model: int) -> None:
        super().__init__()

        self.d_model: int = d_model

        # Learnable lookup table: [vocab_size, d_model]
        self.embedding = nn.Embedding(
            num_embeddings=vocab_size,
            embedding_dim=d_model,
        )

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        """
        Args:
            token_ids (torch.Tensor): Token index tensor of shape [batch, seq_len].

        Returns:
            torch.Tensor: Scaled embeddings of shape [batch, seq_len, d_model].
        """
        # Scale embeddings so their magnitude is compatible with the
        # sinusoidal positional encodings added downstream.
        return self.embedding(token_ids) * math.sqrt(self.d_model)


# ──────────────────────────────────────────────────────────────────────────────
# 2. Positional Encoding
# ──────────────────────────────────────────────────────────────────────────────

class PositionalEncoding(nn.Module):
    """
    Fixed (non-learnable) sinusoidal positional encodings.

    For each position `pos` and each dimension pair `2i` / `2i+1`:

        PE(pos, 2i)   = sin( pos / 10000^(2i / d_model) )
        PE(pos, 2i+1) = cos( pos / 10000^(2i / d_model) )

    The `pe` matrix is registered as a buffer — it is saved/loaded with the
    model state dict but is never updated by the optimizer.

    Args:
        d_model     (int): Dimensionality of the embedding space.
        max_seq_len (int): Maximum sequence length the model will ever see.
    """

    def __init__(self, d_model: int, max_seq_len: int) -> None:
        super().__init__()

        # ── Build the [max_seq_len, d_model] positional encoding matrix ──────

        # Position indices: [max_seq_len, 1]
        position = torch.arange(max_seq_len, dtype=torch.float).unsqueeze(1)

        # Division term: 1 / 10000^(2i / d_model), computed in log-space for
        # numerical stability → shape [d_model // 2]
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float)
            * (-math.log(10000.0) / d_model)
        )

        # Allocate the full PE matrix
        pe = torch.zeros(max_seq_len, d_model)

        # Even indices → sine
        pe[:, 0::2] = torch.sin(position * div_term)

        # Odd indices → cosine
        # Guard against d_model being odd (cosine slice may be one column shorter)
        pe[:, 1::2] = torch.cos(position * div_term[: pe[:, 1::2].shape[1]])

        # Add a batch dimension: [1, max_seq_len, d_model]
        # This allows broadcasting over any batch size during forward().
        pe = pe.unsqueeze(0)

        # Register as a buffer: persisted in state_dict, never trained.
        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Slices the pre-computed PE matrix to match the current sequence length.

        Args:
            x (torch.Tensor): Input tensor of shape [batch, seq_len, d_model].

        Returns:
            torch.Tensor: PE slice of shape [1, seq_len, d_model], ready to
                          broadcast-add onto `x`.
        """
        # self.pe is [1, max_seq_len, d_model]; slice to actual seq_len.
        return self.pe[:, : x.size(1), :]  # type: ignore[index]


# ──────────────────────────────────────────────────────────────────────────────
# 3. Input Wrapper  (Token Embedding + Positional Encoding + Dropout)
# ──────────────────────────────────────────────────────────────────────────────

class InputWrapper(nn.Module):
    """
    Full input pipeline for a Transformer-based LLM.

    Combines:
        1. TokenEmbedding     — maps token IDs → scaled dense vectors.
        2. PositionalEncoding — injects position information via sinusoids.
        3. nn.Dropout         — regularises the summed representation.

    Args:
        vocab_size    (int):   Total vocabulary size.
        d_model       (int):   Embedding / model dimensionality.
        max_seq_len   (int):   Maximum supported sequence length.
        dropout_rate  (float): Dropout probability applied after summation.
    """

    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        max_seq_len: int,
        dropout_rate: float,
    ) -> None:
        super().__init__()

        self.token_embedding     = TokenEmbedding(vocab_size, d_model)
        self.positional_encoding = PositionalEncoding(d_model, max_seq_len)
        self.dropout             = nn.Dropout(p=dropout_rate)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        """
        Args:
            token_ids (torch.Tensor): Long tensor of shape [batch, seq_len].

        Returns:
            torch.Tensor: Contextualised input representation of shape
                          [batch, seq_len, d_model], ready for the encoder stack.
        """
        # 1. Look up and scale token embeddings → [batch, seq_len, d_model]
        tok_emb = self.token_embedding(token_ids)

        # 2. Retrieve the matching positional encoding slice → [1, seq_len, d_model]
        pos_enc = self.positional_encoding(tok_emb)

        # 3. Sum and regularise — broadcasting handles the batch dimension.
        return self.dropout(tok_emb + pos_enc)


# ──────────────────────────────────────────────────────────────────────────────
# Quick smoke-test  (run: python embeddings.py)
# ──────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    # Hyper-parameters
    VOCAB_SIZE   = 32_000
    D_MODEL      = 512
    MAX_SEQ_LEN  = 2048
    DROPOUT_RATE = 0.1
    BATCH_SIZE   = 4
    SEQ_LEN      = 128

    # Build the input pipeline
    input_layer = InputWrapper(
        vocab_size=VOCAB_SIZE,
        d_model=D_MODEL,
        max_seq_len=MAX_SEQ_LEN,
        dropout_rate=DROPOUT_RATE,
    )
    input_layer.eval()  # Disable dropout for deterministic output

    # Dummy token IDs
    dummy_tokens = torch.randint(0, VOCAB_SIZE, (BATCH_SIZE, SEQ_LEN))

    with torch.no_grad():
        output = input_layer(dummy_tokens)

    print("=" * 55)
    print("  InputWrapper smoke-test")
    print("=" * 55)
    print(f"  Input  shape : {list(dummy_tokens.shape)}")
    print(f"  Output shape : {list(output.shape)}")
    print(f"  Expected     : [{BATCH_SIZE}, {SEQ_LEN}, {D_MODEL}]")
    print("=" * 55)

    # Verify PE buffer is not a parameter (non-learnable)
    pe_is_param = any(
        name == "positional_encoding.pe"
        for name, _ in input_layer.named_parameters()
    )
    print(f"  PE is learnable param? -> {pe_is_param}  (should be False)")
    print(f"  PE in state_dict?      -> {'positional_encoding.pe' in input_layer.state_dict()}  (should be True)")
    print("=" * 55)
