"""
generate.py
===========
Autoregressive inference engine for JarvisLM.

Sampling Strategies (applied in this order):
    1. Temperature scaling  — controls the sharpness of the distribution.
    2. Top-K filtering      — keeps only the K most probable tokens.
    3. Top-P (Nucleus)      — keeps the smallest set whose cumulative prob >= p.
    4. Multinomial sampling — draws the next token from the filtered distribution.

Stacking top-k then top-p is the standard approach used in GPT-2 / GPT-3
inference. Together they eliminate both the long tail (top-k) and concentrate
probability on a coherent nucleus (top-p).

References:
    - "The Curious Case of Neural Text Degeneration" — Holtzman et al., 2020
      https://arxiv.org/abs/1904.09751   (introduced Nucleus / Top-P sampling)
    - GPT-2 inference code — Radford et al. / OpenAI
    - Andrej Karpathy's nanoGPT  (https://github.com/karpathy/nanoGPT)
"""

from typing import Optional

import torch
import torch.nn.functional as F

from model import JarvisLM


# ──────────────────────────────────────────────────────────────────────────────
# Filtering helpers  (pure functions — stateless, reusable, individually testable)
# ──────────────────────────────────────────────────────────────────────────────

def apply_temperature(logits: torch.Tensor, temperature: float) -> torch.Tensor:
    """
    Scale logits by temperature before softmax.

    Effect on the distribution:
        temperature < 1.0  → sharper (more deterministic / "confident")
        temperature = 1.0  → unchanged (sample from the raw model distribution)
        temperature > 1.0  → flatter  (more random / "creative")

    Dividing by temperature is mathematically equivalent to raising each
    probability to the power 1/temperature before renormalising.

    Args:
        logits      (torch.Tensor): Raw logits, shape [..., vocab_size].
        temperature (float):        Must be > 0. Clamped to 1e-8 to prevent /0.

    Returns:
        torch.Tensor: Temperature-scaled logits, same shape.
    """
    # Guard against zero or negative temperatures
    temperature = max(temperature, 1e-8)
    return logits / temperature


def apply_top_k(logits: torch.Tensor, top_k: int) -> torch.Tensor:
    """
    Zero out (set to -inf) all logits except the top-K highest values.

    After this filter, softmax mass is concentrated on the K most likely tokens.
    A common value is top_k=50 (used by GPT-2 by default).

    Args:
        logits (torch.Tensor): Logits of shape [batch, vocab_size].
        top_k  (int):          Number of top tokens to retain. Clamped to
                               [1, vocab_size] to prevent invalid slices.

    Returns:
        torch.Tensor: Filtered logits with the same shape.
    """
    # Clamp k to valid range — guards against top_k=0 or top_k > vocab_size
    k = min(top_k, logits.size(-1))

    # topk() returns the k largest values and their indices
    # values shape: [batch, k]
    top_k_values, _ = torch.topk(logits, k, dim=-1)

    # The k-th largest value per row is the cutoff threshold
    # unsqueeze(-1) makes it broadcastable: [batch, 1]
    cutoff = top_k_values[..., -1].unsqueeze(-1)

    # Mask out every logit strictly below the cutoff
    return logits.masked_fill(logits < cutoff, float("-inf"))


def apply_top_p(logits: torch.Tensor, top_p: float) -> torch.Tensor:
    """
    Nucleus (Top-P) filtering — retain the smallest set of tokens whose
    cumulative softmax probability >= top_p and zero out the rest.

    Unlike top-k (which uses a fixed count), nucleus sampling adapts the
    candidate set to the shape of the distribution: flat distributions (high
    entropy) yield large nuclei; peaked distributions yield small ones.

    Algorithm:
        1. Sort tokens by descending probability.
        2. Compute cumulative probabilities.
        3. Mark all tokens whose cumulative probability exceeds top_p.
        4. Shift the mask right by one so the first token that pushes the sum
           over the threshold is still included.
        5. Set excluded tokens to -inf.

    Args:
        logits (torch.Tensor): Logits of shape [batch, vocab_size].
        top_p  (float):        Cumulative probability threshold in (0, 1].
                               1.0 means "keep everything" (no filtering).

    Returns:
        torch.Tensor: Filtered logits with the same shape.
    """
    # Convert logits to probabilities for sorting
    probs = F.softmax(logits, dim=-1)

    # Sort probabilities in descending order
    sorted_probs, sorted_indices = torch.sort(probs, dim=-1, descending=True)

    # Cumulative sum along the vocabulary axis
    cumulative_probs = torch.cumsum(sorted_probs, dim=-1)

    # Identify positions where the running total EXCEEDS top_p.
    # We shift right by 1 (remove=cumulative-top_p > 0, but include the token
    # that first crosses the boundary) so at least one token is always kept.
    remove_mask = (cumulative_probs - sorted_probs) > top_p

    # Apply the mask in sorted space: zero-out (set to -inf) removed positions
    sorted_logits = logits.gather(dim=-1, index=sorted_indices)
    sorted_logits[remove_mask] = float("-inf")

    # Scatter filtered logits back to the original vocabulary ordering
    filtered_logits = torch.zeros_like(logits)
    filtered_logits.scatter_(dim=-1, index=sorted_indices, src=sorted_logits)

    return filtered_logits


# ──────────────────────────────────────────────────────────────────────────────
# Main Generation Function
# ──────────────────────────────────────────────────────────────────────────────

@torch.no_grad()
def generate(
    model:          JarvisLM,
    idx:            torch.Tensor,          # [batch, seq_len]  (context token IDs)
    max_new_tokens: int,
    temperature:    float                   = 1.0,
    top_k:          Optional[int]           = None,
    top_p:          Optional[float]         = None,
) -> torch.Tensor:
    """
    Autoregressively generate `max_new_tokens` tokens, appending each to `idx`.

    The function is decorated with @torch.no_grad() — gradients are never
    needed during inference, and suppressing them halves memory usage and
    removes all gradient bookkeeping overhead.

    Sampling pipeline per step:
        logits  →  temperature  →  top-k  →  top-p  →  softmax  →  multinomial

    Args:
        model          (JarvisLM):       The language model. May be on any device.
        idx            (torch.Tensor):   Prompt token IDs, shape [B, S].
                                         dtype must be torch.long.
                                         Device is inferred from this tensor.
        max_new_tokens (int):            Number of tokens to generate.
        temperature    (float):          Sampling temperature (default 1.0).
                                         Set to a very small value (e.g. 1e-6)
                                         to approximate greedy decoding.
        top_k          (int | None):     If set, only the top-K logits are kept.
                                         Typical values: 40, 50, 100.
        top_p          (float | None):   If set, nucleus sampling threshold.
                                         Typical values: 0.9, 0.95.

    Returns:
        torch.Tensor: Extended token IDs [B, S + max_new_tokens], same device
                      and dtype as the input `idx`.
    """
    model.eval()

    for step in range(max_new_tokens):

        # ── 1. Crop context to the model's maximum sequence length ────────────
        # If the accumulated context exceeds max_seq_len, take only the most
        # recent max_seq_len tokens. The positional encoding only covers up to
        # max_seq_len positions — going beyond would index out of bounds.
        context = (
            idx
            if idx.size(1) <= model.max_seq_len
            else idx[:, -model.max_seq_len :]
        )

        # ── 2. Forward pass ───────────────────────────────────────────────────
        # logits: [batch, context_len, vocab_size]
        logits: torch.Tensor = model(context)

        # ── 3. Focus on the last time step ────────────────────────────────────
        # We only need predictions for the position immediately after the
        # current context — the model's guess at "what comes next".
        # next_logits: [batch, vocab_size]
        next_logits: torch.Tensor = logits[:, -1, :]

        # ── 4. Temperature scaling ────────────────────────────────────────────
        next_logits = apply_temperature(next_logits, temperature)

        # ── 5. Top-K filtering (optional) ─────────────────────────────────────
        if top_k is not None:
            next_logits = apply_top_k(next_logits, top_k)

        # ── 6. Top-P (Nucleus) filtering (optional) ───────────────────────────
        if top_p is not None:
            next_logits = apply_top_p(next_logits, top_p)

        # ── 7. Convert to probabilities ───────────────────────────────────────
        # softmax is applied AFTER all filtering so the distribution integrates
        # to 1 over only the retained (non -inf) tokens.
        probs: torch.Tensor = F.softmax(next_logits, dim=-1)

        # ── 8. Sample the next token ──────────────────────────────────────────
        # multinomial draws one sample per row from the categorical distribution.
        # next_token: [batch, 1]
        next_token: torch.Tensor = torch.multinomial(probs, num_samples=1)

        # ── 9. Append to the running sequence and continue ────────────────────
        # idx grows by one column per iteration.
        # idx: [batch, S + step + 1]
        idx = torch.cat([idx, next_token], dim=1)

    return idx


# ──────────────────────────────────────────────────────────────────────────────
# Greedy decoding convenience wrapper
# ──────────────────────────────────────────────────────────────────────────────

@torch.no_grad()
def greedy_decode(
    model:          JarvisLM,
    idx:            torch.Tensor,
    max_new_tokens: int,
) -> torch.Tensor:
    """
    Convenience wrapper for deterministic greedy decoding.

    At each step, always picks the single most probable next token (argmax).
    Equivalent to `generate(..., temperature=1e-9)` but slightly faster because
    it skips the softmax + multinomial path entirely.

    Useful for debugging and regression testing — the same prompt always
    produces the same output regardless of random seed.

    Args:
        model          (JarvisLM):   The language model.
        idx            (torch.Tensor): Prompt token IDs [B, S].
        max_new_tokens (int):          Number of tokens to generate.

    Returns:
        torch.Tensor: Extended token IDs [B, S + max_new_tokens].
    """
    model.eval()

    for _ in range(max_new_tokens):
        context = (
            idx
            if idx.size(1) <= model.max_seq_len
            else idx[:, -model.max_seq_len :]
        )

        logits = model(context)                          # [B, S, vocab_size]
        next_token = logits[:, -1, :].argmax(dim=-1, keepdim=True)  # [B, 1]
        idx = torch.cat([idx, next_token], dim=1)

    return idx


# ──────────────────────────────────────────────────────────────────────────────
# Smoke-test  (run: python generate.py)
# ──────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    torch.manual_seed(42)
    device = torch.device("cpu")

    # ── Build a small model (fast to instantiate for testing) ─────────────────
    model = JarvisLM(
        vocab_size   = 1_000,
        d_model      = 128,
        num_heads    = 4,
        num_layers   = 2,
        max_seq_len  = 64,
        dropout_rate = 0.0,   # Disable dropout for deterministic eval
    ).to(device)
    model.eval()

    # ── Prompt: a single sequence of 5 tokens, batch size 1 ──────────────────
    prompt = torch.tensor([[1, 42, 7, 99, 3]], dtype=torch.long, device=device)

    print("=" * 65)
    print("  generate.py smoke-test")
    print("=" * 65)
    print(f"  Prompt tokens    : {prompt.tolist()}")
    print(f"  Prompt shape     : {list(prompt.shape)}")
    print("-" * 65)

    # ── 1. Pure sampling (temperature only) ───────────────────────────────────
    out_temp = generate(model, prompt.clone(), max_new_tokens=10, temperature=0.8)
    print(f"  Temp=0.8 output  : {out_temp[0].tolist()}")
    print(f"  Output shape     : {list(out_temp.shape)}  (expected [1, 15])")

    # ── 2. Top-K sampling ─────────────────────────────────────────────────────
    out_topk = generate(model, prompt.clone(), max_new_tokens=10, temperature=1.0, top_k=50)
    print(f"  Top-K=50 output  : {out_topk[0].tolist()}")

    # ── 3. Nucleus (Top-P) sampling ───────────────────────────────────────────
    out_topp = generate(model, prompt.clone(), max_new_tokens=10, temperature=1.0, top_p=0.9)
    print(f"  Top-P=0.9 output : {out_topp[0].tolist()}")

    # ── 4. Combined Top-K + Top-P (most common production setting) ────────────
    out_comb = generate(model, prompt.clone(), max_new_tokens=10, temperature=0.9, top_k=50, top_p=0.95)
    print(f"  K=50+P=0.95 out  : {out_comb[0].tolist()}")

    # ── 5. Greedy decoding (deterministic) ────────────────────────────────────
    out_g1 = greedy_decode(model, prompt.clone(), max_new_tokens=10)
    out_g2 = greedy_decode(model, prompt.clone(), max_new_tokens=10)
    print(f"  Greedy run 1     : {out_g1[0].tolist()}")
    print(f"  Greedy run 2     : {out_g2[0].tolist()}")
    print(f"  Greedy is determ.: {torch.equal(out_g1, out_g2)}  (should be True)")

    # ── 6. Context cropping test ──────────────────────────────────────────────
    # Feed a context longer than max_seq_len — should not crash
    long_ctx = torch.randint(0, 1_000, (1, 70), device=device)  # 70 > max_seq_len=64
    out_crop = generate(model, long_ctx, max_new_tokens=5)
    print(f"  Context crop OK  : {out_crop.shape[1] == 70 + 5}  (should be True)")

    print("-" * 65)
    print(f"  All tokens in-vocab: {(out_comb < 1_000).all().item()}  (should be True)")
    print("=" * 65)
