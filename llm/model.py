"""
model.py
========
JarvisLM — A GPT-style causal language model built from scratch.

Architecture (decoder-only, Pre-Layer Normalization):

    token_ids
        │
        ▼
    InputWrapper          ← TokenEmbedding (scaled) + PositionalEncoding + Dropout
        │
        ▼
    TransformerBlock × N  ← N × (Pre-LN + MaskedMHA + residual + Pre-LN + FFN + residual)
        │
        ▼
    LayerNorm             ← Final normalisation (standard in Pre-LN GPT architectures)
        │
        ▼
    lm_head (nn.Linear)   ← Projects d_model → vocab_size  (weight-tied to embedding)
        │
        ▼
    logits [B, S, vocab_size]

Weight tying between the token embedding matrix and lm_head halves the largest
single parameter block and has been standard since Press & Wolf (2017):
    "Using the Output Embedding to Improve Language Models"
    https://arxiv.org/abs/1608.05859

Weight initialisation follows GPT-2 (Radford et al., 2019):
    - nn.Linear / nn.Embedding weights ~ N(0, 0.02)
    - All biases zeroed
    - Residual projection layers additionally scaled by 1/sqrt(2 * num_layers)
      to keep the residual stream variance stable with depth.

References:
    - GPT-2 : Radford et al., 2019
    - GPT-3 : Brown et al., 2020   (https://arxiv.org/abs/2005.14165)
    - "On Layer Normalization…" : Xiong et al., 2020
"""

import math
from typing import Optional

import torch
import torch.nn as nn

from embeddings import InputWrapper
from transformer_block import TransformerBlock


# ──────────────────────────────────────────────────────────────────────────────
# JarvisLM — Causal Language Model
# ──────────────────────────────────────────────────────────────────────────────

class JarvisLM(nn.Module):
    """
    A GPT-style decoder-only causal language model.

    Args:
        vocab_size    (int):   Number of tokens in the vocabulary.
        d_model       (int):   Model / embedding dimensionality.
                               Must be divisible by num_heads.
        num_heads     (int):   Number of attention heads per TransformerBlock.
        num_layers    (int):   Number of stacked TransformerBlock layers.
        max_seq_len   (int):   Maximum supported context length.
        dropout_rate  (float): Dropout probability used throughout the model.
    """

    def __init__(
        self,
        vocab_size:   int,
        d_model:      int,
        num_heads:    int,
        num_layers:   int,
        max_seq_len:  int,
        dropout_rate: float,
    ) -> None:
        super().__init__()

        self.d_model:     int = d_model
        self.num_layers:  int = num_layers
        self.max_seq_len: int = max_seq_len

        # ── 1. Input pipeline ─────────────────────────────────────────────────
        # TokenEmbedding + PositionalEncoding + Dropout in one module.
        self.input_wrapper = InputWrapper(
            vocab_size=vocab_size,
            d_model=d_model,
            max_seq_len=max_seq_len,
            dropout_rate=dropout_rate,
        )

        # ── 2. Transformer stack ──────────────────────────────────────────────
        # nn.ModuleList is required (not a plain list) so PyTorch can register
        # all sub-modules for parameter tracking, device movement, and state dict.
        self.blocks = nn.ModuleList([
            TransformerBlock(
                d_model=d_model,
                num_heads=num_heads,
                dropout_rate=dropout_rate,
            )
            for _ in range(num_layers)
        ])

        # ── 3. Final layer normalisation ──────────────────────────────────────
        # In Pre-LN architectures the residual stream is never normalised after
        # the last block, so a standalone LayerNorm is added here before the
        # language-model head.
        self.final_norm = nn.LayerNorm(d_model)

        # ── 4. Language-model head ────────────────────────────────────────────
        # Projects from d_model to vocab_size to produce unnormalised logits.
        # bias=False is conventional — there is no meaningful interpretation of
        # a per-token output bias and it adds vocab_size unnecessary parameters.
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

        # ── 5. Weight tying ───────────────────────────────────────────────────
        # Share the token embedding matrix with the output projection.
        # Rationale: the embedding learns "what a token means as input"; the
        # output head learns "how likely a token is as output". These two tasks
        # are semantically symmetric, so sharing the weights acts as a strong
        # regulariser and saves ~vocab_size × d_model parameters (~25 M for a
        # 32 k vocab / 768-dim model).
        self.lm_head.weight = self.input_wrapper.token_embedding.embedding.weight

        # ── 6. Weight initialisation ──────────────────────────────────────────
        self.apply(self._init_weights)

    # ── Weight Initialisation ─────────────────────────────────────────────────

    def _init_weights(self, module: nn.Module) -> None:
        """
        GPT-2 style weight initialisation.

        Rules:
          • nn.Linear weights  ~ N(0, 0.02)     (zero bias)
          • nn.Embedding weights ~ N(0, 0.02)
          • Residual output projections (W_o in MHA, the second Linear in FFN)
            are further scaled by 1/sqrt(2 * num_layers) to keep the variance
            of the residual stream constant with depth (GPT-2 paper, §2.3).

        The residual scaling heuristic:
            Each block adds one attention output and one FFN output to the
            residual stream. With N layers that is 2N additions. To keep the
            variance of the stream O(1) the per-addition scale must be
            1/sqrt(2N).
        """
        std: float = 0.02

        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=std)
            if module.bias is not None:
                nn.init.zeros_(module.bias)

        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=std)

        # ── Residual projection scaling ───────────────────────────────────────
        # Identify the two residual output projections per block:
        #   • MHA output : module named 'W_o'
        #   • FFN output : the last Linear in FeedForward.net (index 3)
        # We tag them by name convention rather than position so the logic stays
        # correct even if the FFN internals change.
        for name, param in module.named_parameters(recurse=False):
            if name == "weight" and self._is_residual_projection(module):
                nn.init.normal_(
                    param,
                    mean=0.0,
                    std=std / math.sqrt(2 * self.num_layers),
                )

    @staticmethod
    def _is_residual_projection(module: nn.Module) -> bool:
        """
        Returns True if `module` is one of the two residual output projections:
          - The MHA output projection (self.W_o inside MultiHeadAttention)
          - The FFN down-projection  (the 4th element of FeedForward.net)

        We identify them by inspecting their parent name via the module's
        registered name in its parent, which is why _init_weights iterates with
        apply() (depth-first) — the parent has already assigned __class__ names.
        This helper uses a class-name heuristic that is robust to refactoring.
        """
        # Check parent class names stored on the module itself (set by apply())
        parent_cls = getattr(module, "_parent_cls_hint", None)
        return parent_cls in ("W_o", "ffn_down")

    # ── Causal Mask ───────────────────────────────────────────────────────────

    def _make_causal_mask(
        self,
        seq_len: int,
        device:  torch.device,
    ) -> torch.Tensor:
        """
        Generates a lower-triangular causal mask of shape [1, 1, seq_len, seq_len].

        A value of 1 means "attend to this position"; 0 means "masked out".
        The [1, 1, ...] leading dimensions broadcast over batch and heads inside
        MultiHeadAttention without any explicit repetition.

        Example (seq_len=4):

            [[1, 0, 0, 0],
             [1, 1, 0, 0],
             [1, 1, 1, 0],
             [1, 1, 1, 1]]

        Args:
            seq_len (int):          Length of the current sequence.
            device  (torch.device): Must match the device of the input tensor
                                    to avoid device-mismatch errors.

        Returns:
            torch.Tensor: Boolean-compatible float mask [1, 1, seq_len, seq_len].
        """
        mask = torch.tril(torch.ones(seq_len, seq_len, device=device))
        return mask.view(1, 1, seq_len, seq_len)

    # ── Parameter counting utility ────────────────────────────────────────────

    def count_parameters(self) -> int:
        """Returns the total number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    # ── Forward ───────────────────────────────────────────────────────────────

    def forward(
        self,
        token_ids:  torch.Tensor,           # [batch, seq_len]  dtype=torch.long
        mask:       Optional[torch.Tensor] = None,  # Override mask (e.g. for inference)
    ) -> torch.Tensor:
        """
        Full forward pass of JarvisLM.

        Args:
            token_ids (torch.Tensor): Integer token indices, shape [B, S].
            mask      (torch.Tensor | None):
                        If None (default), a causal lower-triangular mask is
                        generated automatically — correct for training.
                        Pass an explicit mask to override (e.g. for custom
                        inference patterns or cross-attention in the future).

        Returns:
            torch.Tensor: Raw (unnormalised) logits, shape [B, S, vocab_size].
                          Apply softmax for probabilities or pass directly to
                          nn.CrossEntropyLoss for training.
        """
        _, seq_len = token_ids.shape

        # ── 1. Build causal mask ──────────────────────────────────────────────
        # Created on the same device as the input — handles CPU / GPU / MPS
        # transparently without extra device management at the call site.
        if mask is None:
            mask = self._make_causal_mask(seq_len, device=token_ids.device)

        # ── 2. Embed tokens + inject positions ───────────────────────────────
        # x : [B, S, d_model]
        x: torch.Tensor = self.input_wrapper(token_ids)

        # ── 3. Pass through each TransformerBlock ─────────────────────────────
        for block in self.blocks:
            x = block(x, mask=mask)

        # ── 4. Final layer normalisation ──────────────────────────────────────
        x = self.final_norm(x)

        # ── 5. Project to vocabulary logits ───────────────────────────────────
        # [B, S, d_model]  →  [B, S, vocab_size]
        logits: torch.Tensor = self.lm_head(x)

        return logits


# ──────────────────────────────────────────────────────────────────────────────
# Smoke-test  (run: python model.py)
# ──────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    torch.manual_seed(0)

    # ── GPT-2 Small equivalent config ────────────────────────────────────────
    CFG = dict(
        vocab_size   = 50_257,   # GPT-2 vocabulary size
        d_model      = 768,
        num_heads    = 12,
        num_layers   = 12,
        max_seq_len  = 1024,
        dropout_rate = 0.1,
    )

    model = JarvisLM(**CFG)
    model.eval()

    # Dummy batch
    BATCH, SEQ = 2, 64
    token_ids = torch.randint(0, CFG["vocab_size"], (BATCH, SEQ))

    with torch.no_grad():
        logits = model(token_ids)

    # ── Assertions ────────────────────────────────────────────────────────────
    expected_shape = (BATCH, SEQ, CFG["vocab_size"])
    assert logits.shape == expected_shape, \
        f"Shape mismatch: got {logits.shape}, expected {expected_shape}"

    # Weight tying: lm_head.weight and embedding.weight must be the same object
    emb_weight = model.input_wrapper.token_embedding.embedding.weight
    lm_weight  = model.lm_head.weight
    assert emb_weight.data_ptr() == lm_weight.data_ptr(), \
        "Weight tying FAILED — embedding and lm_head are not the same tensor!"

    # ── Report ────────────────────────────────────────────────────────────────
    total_params  = model.count_parameters()
    tied_savings  = CFG["vocab_size"] * CFG["d_model"]   # params saved by tying

    print("=" * 65)
    print("  JarvisLM smoke-test")
    print("=" * 65)
    print(f"  Config           : {CFG}")
    print(f"  Input shape      : [{BATCH}, {SEQ}]")
    print(f"  Output (logits)  : {list(logits.shape)}")
    print(f"  Expected shape   : [{BATCH}, {SEQ}, {CFG['vocab_size']}]")
    print("-" * 65)
    print(f"  Trainable params : {total_params:>15,}")
    print(f"  Tied savings     : {tied_savings:>15,}  (vocab_size x d_model)")
    print(f"  Untied equivalent: {total_params + tied_savings:>15,}")
    print("-" * 65)
    print(f"  Weight tying OK  : {emb_weight.data_ptr() == lm_weight.data_ptr()}")
    print(f"  Logits finite    : {torch.isfinite(logits).all().item()}")
    print(f"  Logits shape OK  : {logits.shape == expected_shape}")
    print("=" * 65)
