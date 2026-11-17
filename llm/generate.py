
"""
generate.py
============
Autoregressive inference engine for JarvisLM.

Sampling strategies:
    1. Temperature scaling
    2. Top-K filtering
    3. Top-P (Nucleus) filtering
    4. Multinomial sampling
    5. Greedy decoding

Features:
    - EOS-aware generation
    - PAD token suppression
    - Finished sequence padding
    - Context window cropping
    - Model mode preservation
    - Strict input validation
"""

import math
from typing import Optional

import torch
import torch.nn.functional as F

from model import JarvisLM
from tokenizer import JarvisTokenizer


# ============================================================
# VALIDATION
# ============================================================

def validate_generation_inputs(
    idx: torch.Tensor,
    max_new_tokens: int,
    temperature: float,
    top_k: Optional[int],
    top_p: Optional[float],
) -> None:
    """Validate generation arguments before inference."""

    if not isinstance(idx, torch.Tensor):
        raise TypeError("idx must be a torch.Tensor.")

    if idx.ndim != 2:
        raise ValueError(
            f"idx must have shape [batch, seq_len], "
            f"got {tuple(idx.shape)}."
        )

    if idx.dtype != torch.long:
        raise TypeError(
            f"idx must have dtype torch.long, got {idx.dtype}."
        )

    if idx.size(0) == 0 or idx.size(1) == 0:
        raise ValueError(
            "idx must contain a non-empty batch and prompt."
        )

    if (
        not isinstance(max_new_tokens, int)
        or isinstance(max_new_tokens, bool)
        or max_new_tokens < 0
    ):
        raise ValueError(
            "max_new_tokens must be a non-negative integer."
        )

    if (
        not isinstance(temperature, (int, float))
        or not math.isfinite(temperature)
        or temperature <= 0
    ):
        raise ValueError(
            "temperature must be a finite number greater than zero."
        )

    if top_k is not None:
        if (
            not isinstance(top_k, int)
            or isinstance(top_k, bool)
            or top_k < 1
        ):
            raise ValueError(
                "top_k must be a positive integer or None."
            )

    if top_p is not None:
        if (
            not isinstance(top_p, (int, float))
            or not math.isfinite(top_p)
            or not 0 < top_p <= 1
        ):
            raise ValueError(
                "top_p must be in the interval (0, 1]."
            )


def validate_special_token_ids(
    model: JarvisLM,
    eos_token_id: Optional[int],
    pad_token_id: Optional[int],
) -> None:
    """Validate special token IDs against model vocabulary."""

    vocab_size = model.lm_head.out_features

    for name, token_id in (
        ("eos_token_id", eos_token_id),
        ("pad_token_id", pad_token_id),
    ):
        if token_id is not None:
            if not isinstance(token_id, int) or isinstance(token_id, bool):
                raise TypeError(
                    f"{name} must be an integer or None."
                )

            if not 0 <= token_id < vocab_size:
                raise ValueError(
                    f"{name} is outside the vocabulary."
                )

    if (
        eos_token_id is not None
        and eos_token_id == pad_token_id
    ):
        raise ValueError(
            "EOS and PAD token IDs must be different."
        )


def validate_model_input(
    model: JarvisLM,
    idx: torch.Tensor,
) -> None:
    """Validate model device and input token IDs."""

    try:
        model_device = next(model.parameters()).device
    except StopIteration as exc:
        raise ValueError(
            "Model does not contain any parameters."
        ) from exc

    if idx.device != model_device:
        raise ValueError(
            "Input tensor and model must be on the same device."
        )

    vocab_size = model.lm_head.out_features

    if idx.min().item() < 0 or idx.max().item() >= vocab_size:
        raise ValueError(
            "Input contains token IDs outside the vocabulary."
        )

    if model.max_seq_len <= 0:
        raise ValueError(
            "Model max_seq_len must be positive."
        )


# ============================================================
# SAMPLING FILTERS
# ============================================================

def apply_temperature(
    logits: torch.Tensor,
    temperature: float,
) -> torch.Tensor:
    """Scale logits by temperature."""

    if (
        not math.isfinite(temperature)
        or temperature <= 0
    ):
        raise ValueError(
            "temperature must be finite and greater than zero."
        )

    return logits / temperature


def apply_top_k(
    logits: torch.Tensor,
    top_k: int,
) -> torch.Tensor:
    """Keep exactly the top-K highest logits."""

    if logits.ndim < 1 or logits.size(-1) == 0:
        raise ValueError(
            "logits must have a non-empty vocabulary dimension."
        )

    if top_k < 1:
        raise ValueError("top_k must be at least 1.")

    k = min(top_k, logits.size(-1))

    if k == logits.size(-1):
        return logits

    top_k_indices = torch.topk(
        logits,
        k,
        dim=-1,
    ).indices

    keep_mask = torch.zeros_like(
        logits,
        dtype=torch.bool,
    )

    keep_mask.scatter_(
        dim=-1,
        index=top_k_indices,
        value=True,
    )

    return logits.masked_fill(
        ~keep_mask,
        float("-inf"),
    )


def apply_top_p(
    logits: torch.Tensor,
    top_p: float,
) -> torch.Tensor:
    """Apply nucleus sampling."""

    if (
        not math.isfinite(top_p)
        or not 0 < top_p <= 1
    ):
        raise ValueError(
            "top_p must be in the interval (0, 1]."
        )

    if top_p == 1.0:
        return logits

    probs = F.softmax(logits, dim=-1)

    sorted_probs, sorted_indices = torch.sort(
        probs,
        dim=-1,
        descending=True,
    )

    cumulative_probs = torch.cumsum(
        sorted_probs,
        dim=-1,
    )

    remove_mask = cumulative_probs > top_p

    # Preserve the first token that crosses the threshold.
    remove_mask[..., 1:] = remove_mask[..., :-1].clone()
    remove_mask[..., 0] = False

    sorted_logits = logits.gather(
        dim=-1,
        index=sorted_indices,
    )

    sorted_logits = sorted_logits.masked_fill(
        remove_mask,
        float("-inf"),
    )

    filtered_logits = torch.full_like(
        logits,
        float("-inf"),
    )

    filtered_logits.scatter_(
        dim=-1,
        index=sorted_indices,
        src=sorted_logits,
    )

    return filtered_logits


# ============================================================
# TOKEN SELECTION
# ============================================================

def sample_next_token(
    logits: torch.Tensor,
    temperature: float = 1.0,
    top_k: Optional[int] = None,
    top_p: Optional[float] = None,
    pad_token_id: Optional[int] = None,
) -> torch.Tensor:
    """Select the next token using sampling strategies."""

    if logits.ndim < 1 or logits.size(-1) == 0:
        raise ValueError(
            "logits must have a non-empty vocabulary dimension."
        )

    if not torch.isfinite(logits).all():
        raise RuntimeError(
            "Model produced non-finite logits."
        )

    logits = apply_temperature(
        logits,
        temperature,
    )

    if pad_token_id is not None:
        if not 0 <= pad_token_id < logits.size(-1):
            raise ValueError(
                "pad_token_id is outside the vocabulary."
            )

        logits = logits.clone()
        logits[..., pad_token_id] = float("-inf")

    if top_k is not None:
        logits = apply_top_k(
            logits,
            top_k,
        )

    if top_p is not None:
        logits = apply_top_p(
            logits,
            top_p,
        )

    probs = F.softmax(
        logits,
        dim=-1,
    )

    if (
        not torch.isfinite(probs).all()
        or (probs.sum(dim=-1) <= 0).any()
    ):
        raise RuntimeError(
            "Invalid probability distribution during sampling."
        )

    return torch.multinomial(
        probs,
        num_samples=1,
    )


# ============================================================
# AUTOREGRESSIVE GENERATION
# ============================================================

@torch.no_grad()
def generate(
    model: JarvisLM,
    idx: torch.Tensor,
    max_new_tokens: int,
    temperature: float = 1.0,
    top_k: Optional[int] = None,
    top_p: Optional[float] = None,
    eos_token_id: Optional[int] = None,
    pad_token_id: Optional[int] = None,
) -> torch.Tensor:
    """
    Generate tokens autoregressively.

    Stops when every sequence in the batch produces EOS.

    Sequences that finish earlier receive PAD tokens while
    the remaining batch elements continue generating.

    Returns:
        Tensor with shape
        [batch_size, prompt_length + generated_length].
    """

    validate_generation_inputs(
        idx,
        max_new_tokens,
        temperature,
        top_k,
        top_p,
    )

    validate_model_input(
        model,
        idx,
    )

    validate_special_token_ids(
        model,
        eos_token_id,
        pad_token_id,
    )

    previous_mode = model.training

    try:
        model.eval()

        finished = torch.zeros(
            idx.size(0),
            dtype=torch.bool,
            device=idx.device,
        )

        for _ in range(max_new_tokens):

            context = idx[:, -model.max_seq_len:]

            logits = model(context)

            next_logits = logits[:, -1, :].clone()

            next_token = sample_next_token(
                next_logits,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                pad_token_id=pad_token_id,
            )

            if eos_token_id is not None:
                finished_token_id = (
                    pad_token_id
                    if pad_token_id is not None
                    else eos_token_id
                )

                next_token = torch.where(
                    finished.unsqueeze(-1),
                    torch.full_like(
                        next_token,
                        finished_token_id,
                    ),
                    next_token,
                )

            idx = torch.cat(
                [idx, next_token],
                dim=1,
            )

            if eos_token_id is not None:
                finished |= (
                    next_token.squeeze(-1) == eos_token_id
                )

                if finished.all():
                    break

        return idx

    finally:
        model.train(previous_mode)


# ============================================================
# GREEDY DECODING
# ============================================================

@torch.no_grad()
def greedy_decode(
    model: JarvisLM,
    idx: torch.Tensor,
    max_new_tokens: int,
    eos_token_id: Optional[int] = None,
    pad_token_id: Optional[int] = None,
) -> torch.Tensor:
    """Deterministic decoding using argmax."""

    validate_generation_inputs(
        idx,
        max_new_tokens,
        temperature=1.0,
        top_k=None,
        top_p=None,
    )

    validate_model_input(
        model,
        idx,
    )

    validate_special_token_ids(
        model,
        eos_token_id,
        pad_token_id,
    )

    previous_mode = model.training

    try:
        model.eval()

        finished = torch.zeros(
            idx.size(0),
            dtype=torch.bool,
            device=idx.device,
        )

        for _ in range(max_new_tokens):

            context = idx[:, -model.max_seq_len:]

            logits = model(context)

            next_logits = logits[:, -1, :].clone()

            # Validate model output before masking PAD.
            if not torch.isfinite(next_logits).all():
                raise RuntimeError(
                    "Model produced non-finite logits."
                )

            # PAD is intentionally excluded from selection.
            if pad_token_id is not None:
                next_logits[:, pad_token_id] = float("-inf")

            if not torch.isfinite(next_logits).any(dim=-1).all():
                raise RuntimeError(
                    "No valid token available for greedy decoding."
                )

            next_token = next_logits.argmax(
                dim=-1,
                keepdim=True,
            )

            if eos_token_id is not None:
                finished_token_id = (
                    pad_token_id
                    if pad_token_id is not None
                    else eos_token_id
                )

                next_token = torch.where(
                    finished.unsqueeze(-1),
                    torch.full_like(
                        next_token,
                        finished_token_id,
                    ),
                    next_token,
                )

            idx = torch.cat(
                [idx, next_token],
                dim=1,
            )

            if eos_token_id is not None:
                finished |= (
                    next_token.squeeze(-1) == eos_token_id
                )

                if finished.all():
                    break

        return idx

    finally:
        model.train(previous_mode)


# ============================================================
# SMOKE TEST
# ============================================================

if __name__ == "__main__":

    torch.manual_seed(42)

    device = torch.device("cpu")

    tokenizer = JarvisTokenizer.from_file(
        "tokenizer/tokenizer.json"
    )

    model = JarvisLM(
        vocab_size=tokenizer.get_vocab_size(),
        d_model=128,
        num_heads=4,
        num_layers=2,
        max_seq_len=64,
        dropout_rate=0.0,
    ).to(device)

    model.eval()

    prompt_text = "Merhaba, nasılsın?"

    prompt_ids = tokenizer.encode(
        prompt_text,
        add_special_tokens=False,
    )

    prompt = torch.tensor(
        [prompt_ids],
        dtype=torch.long,
        device=device,
    )

    print("=" * 65)
    print("JARVIS GENERATION ENGINE SMOKE TEST")
    print("=" * 65)

    print(f"Vocabulary       : {tokenizer.get_vocab_size()}")
    print(f"EOS token ID     : {tokenizer.eos_token_id}")
    print(f"PAD token ID     : {tokenizer.pad_token_id}")
    print(f"Prompt           : {prompt_text}")
    print(f"Prompt shape     : {list(prompt.shape)}")

    generation_args = {
        "eos_token_id": tokenizer.eos_token_id,
        "pad_token_id": tokenizer.pad_token_id,
    }

    # 1. Temperature sampling
    out_temp = generate(
        model,
        prompt.clone(),
        max_new_tokens=10,
        temperature=0.8,
        **generation_args,
    )

    print("\n[Test 1] Temperature sampling")
    print(f"Output shape: {list(out_temp.shape)}")

    # 2. Top-K sampling
    out_topk = generate(
        model,
        prompt.clone(),
        max_new_tokens=10,
        top_k=50,
        **generation_args,
    )

    print("\n[Test 2] Top-K sampling")
    print(f"Output shape: {list(out_topk.shape)}")

    # 3. Top-P sampling
    out_topp = generate(
        model,
        prompt.clone(),
        max_new_tokens=10,
        top_p=0.9,
        **generation_args,
    )

    print("\n[Test 3] Top-P sampling")
    print(f"Output shape: {list(out_topp.shape)}")

    # 4. Combined sampling
    out_comb = generate(
        model,
        prompt.clone(),
        max_new_tokens=10,
        temperature=0.9,
        top_k=50,
        top_p=0.95,
        **generation_args,
    )

    print("\n[Test 4] Combined sampling")
    print(f"Output shape: {list(out_comb.shape)}")

    # 5. Greedy decoding
    out_g1 = greedy_decode(
        model,
        prompt.clone(),
        max_new_tokens=10,
        **generation_args,
    )

    out_g2 = greedy_decode(
        model,
        prompt.clone(),
        max_new_tokens=10,
        **generation_args,
    )

    print("\n[Test 5] Greedy decoding")
    print(f"Deterministic: {torch.equal(out_g1, out_g2)}")

    # 6. Context cropping
    long_ctx = torch.randint(
        0,
        tokenizer.get_vocab_size(),
        (1, 70),
        device=device,
    )

    out_crop = generate(
        model,
        long_ctx,
        max_new_tokens=5,
        **generation_args,
    )

    print("\n[Test 6] Context cropping")
    print(f"Context crop OK: {out_crop.shape[1] == 75}")

    # 7. Model mode preservation
    model.train()

    _ = generate(
        model,
        prompt.clone(),
        max_new_tokens=2,
        **generation_args,
    )

    train_mode_kept = model.training

    model.eval()

    _ = generate(
        model,
        prompt.clone(),
        max_new_tokens=2,
        **generation_args,
    )

    eval_mode_kept = not model.training

    print("\n[Test 7] Model mode preservation")
    print(f"Train mode kept: {train_mode_kept}")
    print(f"Eval mode kept : {eval_mode_kept}")

    # 8. Top-K exact filtering
    test_logits = torch.tensor(
        [[5.0, 4.0, 3.0, 2.0, 1.0]]
    )

    filtered_logits = apply_top_k(
        test_logits,
        top_k=2,
    )

    kept_count = torch.isfinite(
        filtered_logits
    ).sum().item()

    print("\n[Test 8] Top-K filtering")
    print(f"Exactly K tokens kept: {kept_count == 2}")

    # 9. Vocabulary range
    all_tokens_valid = (
        (out_comb >= 0)
        & (out_comb < tokenizer.get_vocab_size())
    ).all().item()

    print("\n[Test 9] Vocabulary validation")
    print(f"All tokens valid: {all_tokens_valid}")

    print("=" * 65)
