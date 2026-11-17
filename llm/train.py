
"""
train.py
========
Training pipeline for JarvisLM.

Features:
    - Custom Turkish BPE tokenizer
    - Separate train / validation corpus loading
    - Document-aware corpus tokenization
    - AdamW with selective weight decay
    - Assistant-only loss masking
    - Linear warmup + cosine decay
    - Gradient clipping
    - Token-weighted validation loss
    - Atomic checkpoint saving
    - Checkpoint loading and training resume
    - Python / PyTorch RNG state preservation
    - Automatic device selection (CUDA > MPS > CPU)
    - Shared training engine for pretraining and instruction tuning
"""

import math
import os
import random
import time

from dataclasses import asdict, dataclass, field
from typing import Optional

import torch
import torch.nn as nn

from torch.utils.data import DataLoader

from dataset import (
    Tokenizer,
    create_dataloader,
    create_corpus_dataloader,
)

from chat_dataset import create_chat_dataloader
from model import JarvisLM


# ============================================================
# PATHS
# ============================================================

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

DEFAULT_TOKENIZER_PATH = os.path.join(
    _SCRIPT_DIR,
    "tokenizer",
    "tokenizer.json",
)

DEFAULT_TRAIN_CORPUS_PATH = os.path.join(
    _SCRIPT_DIR,
    "data",
    "corpus",
    "train_corpus.txt",
)

DEFAULT_VAL_CORPUS_PATH = os.path.join(
    _SCRIPT_DIR,
    "data",
    "corpus",
    "val_corpus.txt",
)

DEFAULT_CHECKPOINT_DIR = os.path.join(
    _SCRIPT_DIR,
    "checkpoints",
    "turkish_pretraining",
)


def resolve_path(path: str) -> str:
    """Resolve relative paths from the llm directory."""

    if os.path.isabs(path):
        return path

    return os.path.join(_SCRIPT_DIR, path)


# ============================================================
# 1. CONFIGURATION
# ============================================================

@dataclass
class TrainConfig:
    """Central configuration for a JarvisLM training run."""

    # Model
    vocab_size: int = 16_000
    d_model: int = 256
    num_heads: int = 4
    num_layers: int = 4
    max_seq_len: int = 256
    dropout_rate: float = 0.1

    # Tokenizer
    tokenizer_path: str = DEFAULT_TOKENIZER_PATH

    # Pretraining corpus
    corpus_path: str = DEFAULT_TRAIN_CORPUS_PATH
    val_corpus_path: str = DEFAULT_VAL_CORPUS_PATH

    # Optional in-memory text data
    train_text: str = ""
    val_text: str = ""

    # Data
    batch_size: int = 2
    num_workers: int = 0

    # Optimizer
    max_lr: float = 3e-4
    min_lr: float = 3e-5
    warmup_steps: int = 100
    max_steps: int = 5_000
    weight_decay: float = 0.1
    grad_clip: float = 1.0
    betas: tuple = (0.9, 0.95)

    # Checkpointing / logging
    checkpoint_dir: str = field(
        default_factory=lambda: DEFAULT_CHECKPOINT_DIR
    )

    save_every: int = 500
    log_every: int = 10
    eval_every: int = 250
    eval_iters: int = 20

    # Resume existing training
    resume_from: Optional[str] = None

    # Initialize from pretrained weights
    pretrained_from: Optional[str] = None


def validate_config(cfg: TrainConfig) -> None:
    """Validate training configuration before starting."""

    if cfg.vocab_size <= 0:
        raise ValueError("vocab_size must be positive.")

    if cfg.d_model <= 0 or cfg.num_heads <= 0:
        raise ValueError("d_model and num_heads must be positive.")

    if cfg.d_model % cfg.num_heads != 0:
        raise ValueError("d_model must be divisible by num_heads.")

    if cfg.num_layers <= 0:
        raise ValueError("num_layers must be positive.")

    if cfg.max_seq_len < 2:
        raise ValueError("max_seq_len must be at least 2.")

    if not 0.0 <= cfg.dropout_rate < 1.0:
        raise ValueError("dropout_rate must be in [0, 1).")

    if cfg.batch_size <= 0:
        raise ValueError("batch_size must be positive.")

    if cfg.num_workers < 0:
        raise ValueError("num_workers cannot be negative.")

    if cfg.max_steps <= 0:
        raise ValueError("max_steps must be positive.")

    if cfg.warmup_steps < 0:
        raise ValueError("warmup_steps cannot be negative.")

    if cfg.max_lr <= 0 or cfg.min_lr < 0:
        raise ValueError("Learning rates must be non-negative.")

    if cfg.min_lr > cfg.max_lr:
        raise ValueError("min_lr cannot exceed max_lr.")

    if cfg.weight_decay < 0:
        raise ValueError("weight_decay cannot be negative.")

    if cfg.grad_clip < 0:
        raise ValueError("grad_clip cannot be negative.")

    if len(cfg.betas) != 2:
        raise ValueError("betas must contain exactly two values.")

    if not all(0.0 <= beta < 1.0 for beta in cfg.betas):
        raise ValueError("AdamW betas must be in [0, 1).")

    if cfg.log_every <= 0:
        raise ValueError("log_every must be positive.")

    if cfg.eval_every <= 0:
        raise ValueError("eval_every must be positive.")

    if cfg.eval_iters <= 0:
        raise ValueError("eval_iters must be positive.")

    if cfg.save_every < 0:
        raise ValueError("save_every cannot be negative.")

    if cfg.resume_from and cfg.pretrained_from:
        raise ValueError(
            "resume_from and pretrained_from cannot be used together."
        )


# ============================================================
# 2. TOKENIZER
# ============================================================

def load_tokenizer(cfg: TrainConfig) -> Tokenizer:
    """Load tokenizer and synchronize vocabulary size."""

    tokenizer_path = resolve_path(cfg.tokenizer_path)

    if not os.path.isfile(tokenizer_path):
        raise FileNotFoundError(
            f"Tokenizer not found: {tokenizer_path}"
        )

    tokenizer = Tokenizer(tokenizer_path)

    actual_vocab_size = tokenizer.vocab_size

    if cfg.vocab_size != actual_vocab_size:
        print(
            f"  [tokenizer] Updating vocabulary size: "
            f"{cfg.vocab_size:,} -> {actual_vocab_size:,}"
        )

        cfg.vocab_size = actual_vocab_size

    cfg.tokenizer_path = tokenizer_path

    print(f"  Tokenizer        : {tokenizer_path}")
    print(f"  Vocabulary size : {actual_vocab_size:,}")
    print(f"  EOS token ID    : {tokenizer.eos_token_id}")
    print(f"  PAD token ID    : {tokenizer.pad_token_id}")

    return tokenizer


# ============================================================
# 3. DEVICE
# ============================================================

def get_device() -> torch.device:
    """Select the best available compute device."""

    if torch.cuda.is_available():
        return torch.device("cuda")

    if (
        hasattr(torch.backends, "mps")
        and torch.backends.mps.is_available()
    ):
        return torch.device("mps")

    return torch.device("cpu")


# ============================================================
# 4. OPTIMIZER
# ============================================================

def build_optimizer(
    model: JarvisLM,
    cfg: TrainConfig,
) -> torch.optim.AdamW:
    """Build AdamW with selective weight decay."""

    all_params = {
        name: param
        for name, param in model.named_parameters()
        if param.requires_grad
    }

    decay_params = [
        param
        for param in all_params.values()
        if param.dim() >= 2
    ]

    no_decay_params = [
        param
        for param in all_params.values()
        if param.dim() < 2
    ]

    param_groups = [
        {
            "params": decay_params,
            "weight_decay": cfg.weight_decay,
        },
        {
            "params": no_decay_params,
            "weight_decay": 0.0,
        },
    ]

    n_decay = sum(p.numel() for p in decay_params)
    n_no_decay = sum(p.numel() for p in no_decay_params)

    print(
        f"  Optimizer: {n_decay:,} params with weight decay, "
        f"{n_no_decay:,} without"
    )

    return torch.optim.AdamW(
        param_groups,
        lr=cfg.max_lr,
        betas=cfg.betas,
        eps=1e-8,
    )


# ============================================================
# 5. LEARNING RATE
# ============================================================

def get_lr(step: int, cfg: TrainConfig) -> float:
    """Linear warmup followed by cosine decay."""

    if cfg.warmup_steps > 0 and step < cfg.warmup_steps:
        return cfg.max_lr * (step + 1) / cfg.warmup_steps

    if step >= cfg.max_steps:
        return cfg.min_lr

    decay_steps = cfg.max_steps - cfg.warmup_steps

    if decay_steps <= 0:
        return cfg.min_lr

    progress = (step - cfg.warmup_steps) / decay_steps
    progress = min(max(progress, 0.0), 1.0)

    cosine_decay = 0.5 * (
        1.0 + math.cos(math.pi * progress)
    )

    return (
        cfg.min_lr
        + (cfg.max_lr - cfg.min_lr) * cosine_decay
    )


# ============================================================
# 6. LOSS
# ============================================================

def compute_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
) -> torch.Tensor:
    """Compute next-token prediction cross-entropy loss."""

    if logits.ndim != 3:
        raise ValueError(
            f"Expected 3D logits, got {tuple(logits.shape)}."
        )

    if targets.ndim != 2:
        raise ValueError(
            f"Expected 2D targets, got {tuple(targets.shape)}."
        )

    if targets.dtype != torch.long:
        raise TypeError("targets must have dtype torch.long.")

    if logits.shape[:2] != targets.shape:
        raise ValueError(
            "Logits and targets have incompatible shapes."
        )

    batch_size, seq_len, vocab_size = logits.shape

    if targets.ne(-100).sum().item() == 0:
        raise ValueError(
            "All target positions are masked (-100)."
        )

    return nn.functional.cross_entropy(
        logits.reshape(batch_size * seq_len, vocab_size),
        targets.reshape(batch_size * seq_len),
        ignore_index=-100,
    )


# ============================================================
# 7. VALIDATION
# ============================================================

@torch.no_grad()
def estimate_val_loss(
    model: JarvisLM,
    val_loader: DataLoader,
    device: torch.device,
    eval_iters: int,
) -> float:
    """
    Estimate validation loss using active-token weighting.

    Each token contributes equally to the final loss.
    Masked targets (-100) are excluded.
    The original model training mode is restored afterward.
    """

    if eval_iters <= 0:
        raise ValueError("eval_iters must be positive.")

    if len(val_loader) == 0:
        raise ValueError("Validation DataLoader is empty.")

    was_training = model.training
    model.eval()

    total_loss = 0.0
    total_tokens = 0

    try:
        val_iter = iter(val_loader)

        for _ in range(eval_iters):

            try:
                xb, yb = next(val_iter)

            except StopIteration:
                val_iter = iter(val_loader)

                try:
                    xb, yb = next(val_iter)

                except StopIteration:
                    raise ValueError(
                        "Validation DataLoader produced no batches."
                    )

            xb = xb.to(device)
            yb = yb.to(device)

            logits = model(xb)

            batch_size, seq_len, vocab_size = logits.shape

            batch_loss = nn.functional.cross_entropy(
                logits.reshape(
                    batch_size * seq_len,
                    vocab_size,
                ),
                yb.reshape(batch_size * seq_len),
                ignore_index=-100,
                reduction="sum",
            )

            active_tokens = int(yb.ne(-100).sum().item())

            if active_tokens == 0:
                continue

            total_loss += batch_loss.item()
            total_tokens += active_tokens

        if total_tokens == 0:
            raise ValueError(
                "Validation produced no active target tokens."
            )

        return total_loss / total_tokens

    finally:
        model.train(was_training)


# ============================================================
# 8. RANDOM STATE
# ============================================================

def capture_rng_state() -> dict:
    """Capture random number generator states."""

    state = {
        "python": random.getstate(),
        "torch": torch.get_rng_state(),
    }

    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()

    try:
        import numpy as np
        state["numpy"] = np.random.get_state()
    except ImportError:
        pass

    return state


def restore_rng_state(state: Optional[dict]) -> None:
    """Restore previously saved random number generator states."""

    if not state:
        return

    if "python" in state:
        random.setstate(state["python"])

    if "torch" in state:
        torch.set_rng_state(state["torch"])

    if "cuda" in state and torch.cuda.is_available():
        try:
            torch.cuda.set_rng_state_all(state["cuda"])
        except RuntimeError:
            print("  [warning] CUDA RNG state could not be restored.")

    if "numpy" in state:
        try:
            import numpy as np
            np.random.set_state(state["numpy"])
        except ImportError:
            pass


# ============================================================
# 9. CHECKPOINTS
# ============================================================

def _read_checkpoint(path: str) -> dict:
    """Read a checkpoint file."""

    path = resolve_path(path)

    if not os.path.isfile(path):
        raise FileNotFoundError(
            f"Checkpoint not found: {path}"
        )

    checkpoint = torch.load(
        path,
        map_location="cpu",
        weights_only=False,
    )

    if not isinstance(checkpoint, dict):
        raise TypeError("Checkpoint must contain a dictionary.")

    return checkpoint


def save_checkpoint(
    model: JarvisLM,
    optimizer: torch.optim.AdamW,
    step: int,
    val_loss: float,
    cfg: TrainConfig,
    filename: str,
) -> str:
    """Save model, optimizer, config and RNG states atomically."""

    checkpoint_dir = resolve_path(cfg.checkpoint_dir)
    os.makedirs(checkpoint_dir, exist_ok=True)

    if os.path.isabs(filename):
        path = filename
    else:
        path = os.path.join(checkpoint_dir, filename)

    os.makedirs(os.path.dirname(path), exist_ok=True)

    temp_path = path + ".tmp"

    checkpoint = {
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "step": step,
        "val_loss": val_loss,
        "config": asdict(cfg),
        "rng_state": capture_rng_state(),
    }

    try:
        torch.save(checkpoint, temp_path)
        os.replace(temp_path, path)

    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)

    print(
        f"  [ckpt] Saved -> {path} "
        f"(step={step}, val_loss={val_loss:.4f})"
    )

    return path


def load_checkpoint(
    path: str,
    model: JarvisLM,
    optimizer: Optional[torch.optim.AdamW] = None,
    restore_rng: bool = True,
) -> tuple[int, float]:
    """Resume an existing training run."""

    checkpoint = _read_checkpoint(path)

    if "model_state" not in checkpoint:
        raise KeyError("Checkpoint does not contain 'model_state'.")

    model.load_state_dict(
        checkpoint["model_state"],
        strict=True,
    )

    if optimizer is not None:

        if "optimizer_state" not in checkpoint:
            raise KeyError(
                "Checkpoint does not contain 'optimizer_state'."
            )

        optimizer.load_state_dict(
            checkpoint["optimizer_state"]
        )

    step = int(checkpoint.get("step", 0))
    val_loss = float(checkpoint.get("val_loss", float("inf")))

    if step < 0:
        raise ValueError("Checkpoint step cannot be negative.")

    if restore_rng:
        restore_rng_state(checkpoint.get("rng_state"))

    print(
        f"  [ckpt] Loaded <- {path} "
        f"(step={step}, val_loss={val_loss:.4f})"
    )

    return step, val_loss


def load_pretrained_weights(
    path: str,
    model: JarvisLM,
) -> None:
    """Initialize a new model using compatible pretrained weights."""

    checkpoint = _read_checkpoint(path)

    if "model_state" not in checkpoint:
        raise KeyError(
            "Pretrained checkpoint does not contain 'model_state'."
        )

    pretrained_state = checkpoint["model_state"]

    if not isinstance(pretrained_state, dict):
        raise TypeError("'model_state' must be a state dictionary.")

    source_config = checkpoint.get("config", {})

    if isinstance(source_config, dict):

        architecture_fields = (
            "vocab_size",
            "d_model",
            "num_heads",
            "num_layers",
        )

        for field_name in architecture_fields:

            source_value = source_config.get(field_name)
            target_value = getattr(model, field_name, None)

            if (
                source_value is not None
                and target_value is not None
                and source_value != target_value
            ):
                raise ValueError(
                    f"Incompatible pretrained architecture: "
                    f"{field_name} is {source_value}, "
                    f"current model uses {target_value}."
                )

    target_state = model.state_dict()

    positional_keys = [
        key
        for key in target_state
        if key.endswith("positional_encoding.pe")
    ]

    if len(positional_keys) != 1:
        raise RuntimeError(
            "Could not uniquely identify positional encoding buffer."
        )

    positional_key = positional_keys[0]

    if positional_key not in pretrained_state:
        raise KeyError(
            f"Pretrained checkpoint is missing {positional_key!r}."
        )

    source_pe = pretrained_state[positional_key]
    target_pe = target_state[positional_key]

    if source_pe.shape != target_pe.shape:
        print(
            "  [pretrained] Positional encoding shape changed: "
            f"{tuple(source_pe.shape)} -> {tuple(target_pe.shape)}"
        )

        pretrained_state = dict(pretrained_state)
        pretrained_state[positional_key] = target_pe.clone()

    model.load_state_dict(pretrained_state, strict=True)

    print(f"  [pretrained] Weights loaded <- {path}")
    print("  [pretrained] Optimizer state was not loaded.")
    print("  [pretrained] Training will start from step 0.")


# ============================================================
# 10. SHARED TRAINING ENGINE
# ============================================================

def _run_training(
    model: JarvisLM,
    optimizer: torch.optim.AdamW,
    train_loader: DataLoader,
    val_loader: Optional[DataLoader],
    cfg: TrainConfig,
    device: torch.device,
    mode: str,
) -> JarvisLM:
    """Shared engine for pretraining and instruction tuning."""

    if len(train_loader) == 0:
        raise ValueError("Training DataLoader is empty.")

    if mode not in ("pretrain", "chat"):
        raise ValueError(
            f"Unsupported training mode: {mode!r}."
        )

    has_val = val_loader is not None

    if has_val and len(val_loader) == 0:
        raise ValueError("Validation DataLoader is empty.")

    global_step = 0
    best_val_loss = float("inf")
    last_val_loss = None
    last_train_loss = float("inf")

    if cfg.resume_from:
        global_step, best_val_loss = load_checkpoint(
            cfg.resume_from,
            model,
            optimizer,
            restore_rng=True,
        )

        if global_step > cfg.max_steps:
            raise ValueError(
                f"Checkpoint step ({global_step}) exceeds "
                f"max_steps ({cfg.max_steps})."
            )

    elif cfg.pretrained_from:
        load_pretrained_weights(
            cfg.pretrained_from,
            model,
        )

    model.train()
    train_iter = iter(train_loader)

    print(f"  Max steps        : {cfg.max_steps:,}")
    print(f"  Starting step    : {global_step:,}")
    print(f"  Warmup steps     : {cfg.warmup_steps:,}")
    print(f"  LR [{cfg.min_lr:.2e} -> {cfg.max_lr:.2e}]")

    if cfg.resume_from:
        print("  Resume           : enabled")

    if cfg.pretrained_from:
        print("  Pretrained       : enabled")

    print("=" * 65)

    log_start = time.time()
    tokens_since_log = 0

    while global_step < cfg.max_steps:

        try:
            xb, yb = next(train_iter)

        except StopIteration:
            train_iter = iter(train_loader)

            try:
                xb, yb = next(train_iter)

            except StopIteration:
                raise RuntimeError(
                    "Training DataLoader could not produce a batch."
                )

        xb = xb.to(device)
        yb = yb.to(device)

        if mode == "chat":
            active_tokens = int(yb.ne(-100).sum().item())
        else:
            active_tokens = yb.numel()

        if active_tokens == 0:
            raise ValueError(
                "Training batch contains no active target tokens."
            )

        tokens_since_log += active_tokens

        optimizer.zero_grad(set_to_none=True)

        logits = model(xb)
        loss = compute_loss(logits, yb)

        if not torch.isfinite(loss):
            raise RuntimeError(
                f"Non-finite loss at step {global_step + 1}."
            )

        loss.backward()

        if cfg.grad_clip > 0.0:
            nn.utils.clip_grad_norm_(
                model.parameters(),
                cfg.grad_clip,
            )

        lr = get_lr(global_step, cfg)

        for group in optimizer.param_groups:
            group["lr"] = lr

        optimizer.step()
        global_step += 1

        last_train_loss = loss.item()

        if global_step % cfg.log_every == 0:

            elapsed = max(time.time() - log_start, 1e-6)
            tokens_per_sec = tokens_since_log / elapsed

            print(
                f"  step {global_step:>6} / {cfg.max_steps}"
                f"  | loss {loss.item():.4f}"
                f"  | lr {lr:.2e}"
                f"  | tok/s {tokens_per_sec:,.0f}"
            )

            log_start = time.time()
            tokens_since_log = 0

        if has_val and global_step % cfg.eval_every == 0:

            val_loss = estimate_val_loss(
                model,
                val_loader,
                device,
                cfg.eval_iters,
            )

            last_val_loss = val_loss
            is_best = val_loss < best_val_loss

            print(
                f"\n  [eval] step {global_step}"
                f"  val_loss={val_loss:.4f}"
                f"  {'(new best!)' if is_best else ''}"
            )

            if is_best:
                best_val_loss = val_loss

                save_checkpoint(
                    model=model,
                    optimizer=optimizer,
                    step=global_step,
                    val_loss=val_loss,
                    cfg=cfg,
                    filename=(
                        "best_chat_model.pt"
                        if mode == "chat"
                        else "best_model.pt"
                    ),
                )

            model.train()

        if (
            cfg.save_every > 0
            and global_step % cfg.save_every == 0
        ):

            checkpoint_loss = (
                last_val_loss
                if last_val_loss is not None
                else last_train_loss
            )

            prefix = "chat_ckpt" if mode == "chat" else "ckpt"

            save_checkpoint(
                model=model,
                optimizer=optimizer,
                step=global_step,
                val_loss=checkpoint_loss,
                cfg=cfg,
                filename=f"{prefix}_step_{global_step:06d}.pt",
            )

    # Final validation
    if has_val:
        last_val_loss = estimate_val_loss(
            model,
            val_loader,
            device,
            cfg.eval_iters,
        )

        print(
            f"\n  [final eval] val_loss={last_val_loss:.4f}"
        )

        if last_val_loss < best_val_loss:
            best_val_loss = last_val_loss

            save_checkpoint(
                model=model,
                optimizer=optimizer,
                step=global_step,
                val_loss=last_val_loss,
                cfg=cfg,
                filename=(
                    "best_chat_model.pt"
                    if mode == "chat"
                    else "best_model.pt"
                ),
            )

    print()
    print("=" * 65)

    if mode == "chat":
        print(
            f"  Instruction tuning complete — {global_step:,} steps"
        )
    else:
        print(f"  Pretraining complete — {global_step:,} steps")

    print("=" * 65)

    final_loss = (
        last_val_loss
        if last_val_loss is not None
        else last_train_loss
    )

    final_filename = (
        "final_chat_model.pt"
        if mode == "chat"
        else "final_model.pt"
    )

    save_checkpoint(
        model=model,
        optimizer=optimizer,
        step=global_step,
        val_loss=final_loss,
        cfg=cfg,
        filename=final_filename,
    )

    model.eval()
    return model


# ============================================================
# 11. PRETRAINING
# ============================================================

def train(cfg: TrainConfig) -> JarvisLM:
    """Pretrain JarvisLM using corpus files or in-memory text."""

    validate_config(cfg)

    device = get_device()

    print()
    print("=" * 65)
    print("  JarvisLM Turkish Pretraining")
    print("=" * 65)
    print(f"  Device           : {device}")

    tokenizer = load_tokenizer(cfg)

    train_loader = None

    if cfg.train_text:
        print("  Training data    : using in-memory text")

        train_loader = create_dataloader(
            text=cfg.train_text,
            tokenizer=tokenizer,
            max_seq_len=cfg.max_seq_len,
            batch_size=cfg.batch_size,
            shuffle=True,
            num_workers=cfg.num_workers,
            pin_memory=(device.type == "cuda"),
            drop_last=True,
        )

    else:
        train_corpus_path = resolve_path(cfg.corpus_path)

        if not os.path.isfile(train_corpus_path):
            raise FileNotFoundError(
                f"Training corpus not found: {train_corpus_path}"
            )

        print(f"  Train corpus     : {train_corpus_path}")

        train_loader = create_corpus_dataloader(
            corpus_path=train_corpus_path,
            tokenizer=tokenizer,
            max_seq_len=cfg.max_seq_len,
            batch_size=cfg.batch_size,
            shuffle=True,
            num_workers=cfg.num_workers,
            pin_memory=(device.type == "cuda"),
            drop_last=True,
        )

    print(f"  Train batches    : {len(train_loader):,}")

    val_loader = None

    if cfg.val_text:
        print("  Validation       : using in-memory text")

        val_loader = create_dataloader(
            text=cfg.val_text,
            tokenizer=tokenizer,
            max_seq_len=cfg.max_seq_len,
            batch_size=cfg.batch_size,
            shuffle=False,
            num_workers=cfg.num_workers,
            pin_memory=(device.type == "cuda"),
            drop_last=False,
        )

    else:
        val_corpus_path = resolve_path(cfg.val_corpus_path)

        if os.path.isfile(val_corpus_path):
            print(f"  Validation corpus: {val_corpus_path}")

            val_loader = create_corpus_dataloader(
                corpus_path=val_corpus_path,
                tokenizer=tokenizer,
                max_seq_len=cfg.max_seq_len,
                batch_size=cfg.batch_size,
                shuffle=False,
                num_workers=cfg.num_workers,
                pin_memory=(device.type == "cuda"),
                drop_last=False,
            )

        else:
            print(
                f"  [warning] Validation corpus not found: "
                f"{val_corpus_path}"
            )
            print("  Validation       : disabled")

    if val_loader is not None:
        print(f"  Val batches      : {len(val_loader):,}")

    model = JarvisLM(
        vocab_size=cfg.vocab_size,
        d_model=cfg.d_model,
        num_heads=cfg.num_heads,
        num_layers=cfg.num_layers,
        max_seq_len=cfg.max_seq_len,
        dropout_rate=cfg.dropout_rate,
    ).to(device)

    print(f"  Parameters       : {model.count_parameters():,}")

    optimizer = build_optimizer(model, cfg)

    return _run_training(
        model=model,
        optimizer=optimizer,
        train_loader=train_loader,
        val_loader=val_loader,
        cfg=cfg,
        device=device,
        mode="pretrain",
    )


# ============================================================
# 12. INSTRUCTION TUNING
# ============================================================

def train_chat(
    jsonl_path: str,
    cfg: TrainConfig,
    val_jsonl_path: Optional[str] = None,
) -> JarvisLM:
    """Instruction-tune using JSONL conversation data."""

    validate_config(cfg)

    device = get_device()

    jsonl_path = resolve_path(jsonl_path)

    if not os.path.isfile(jsonl_path):
        raise FileNotFoundError(
            f"Training JSONL not found: {jsonl_path}"
        )

    if val_jsonl_path:
        val_jsonl_path = resolve_path(val_jsonl_path)

        if not os.path.isfile(val_jsonl_path):
            raise FileNotFoundError(
                f"Validation JSONL not found: {val_jsonl_path}"
            )

    print()
    print("=" * 65)
    print("  JarvisLM Instruction Tuning")
    print("=" * 65)
    print(f"  Device           : {device}")
    print(f"  JSONL            : {jsonl_path}")

    tokenizer = load_tokenizer(cfg)

    train_loader = create_chat_dataloader(
        jsonl_path=jsonl_path,
        max_seq_len=cfg.max_seq_len,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        pad_token_id=tokenizer.pad_token_id,
        pin_memory=(device.type == "cuda"),
        drop_last=True,
        tokenizer_path=cfg.tokenizer_path,
    )

    val_loader = None

    if val_jsonl_path:
        val_loader = create_chat_dataloader(
            jsonl_path=val_jsonl_path,
            max_seq_len=cfg.max_seq_len,
            batch_size=cfg.batch_size,
            shuffle=False,
            num_workers=cfg.num_workers,
            pin_memory=(device.type == "cuda"),
            drop_last=False,
            tokenizer_path=cfg.tokenizer_path,
        )

    print(f"  Train batches    : {len(train_loader):,}")

    if val_loader is not None:
        print(f"  Val batches      : {len(val_loader):,}")

    model = JarvisLM(
        vocab_size=cfg.vocab_size,
        d_model=cfg.d_model,
        num_heads=cfg.num_heads,
        num_layers=cfg.num_layers,
        max_seq_len=cfg.max_seq_len,
        dropout_rate=cfg.dropout_rate,
    ).to(device)

    print(f"  Parameters       : {model.count_parameters():,}")

    optimizer = build_optimizer(model, cfg)

    return _run_training(
        model=model,
        optimizer=optimizer,
        train_loader=train_loader,
        val_loader=val_loader,
        cfg=cfg,
        device=device,
        mode="chat",
    )


# ============================================================
# 13. CONFIGURATION SMOKE TEST
# ============================================================

if __name__ == "__main__":

    print("JARVIS Training Configuration Smoke Test")
    print("========================================")

    torch.manual_seed(0)
    random.seed(0)

    cfg = TrainConfig()

    print("\n[Test 1] Configuration validation")
    validate_config(cfg)
    print("Configuration: OK")

    print("\n[Test 2] Custom tokenizer")
    tokenizer = load_tokenizer(cfg)

    assert tokenizer.vocab_size == 16_000
    assert tokenizer.eos_token_id >= 0
    assert tokenizer.pad_token_id >= 0

    print("Tokenizer loading: OK")

    print("\n[Test 3] Vocabulary synchronization")
    assert cfg.vocab_size == tokenizer.vocab_size

    print("Vocabulary:", cfg.vocab_size)
    print("Vocabulary synchronization: OK")

    print("\n[Test 4] Corpus paths")
    assert os.path.isfile(resolve_path(cfg.corpus_path))
    assert os.path.isfile(resolve_path(cfg.val_corpus_path))

    print("Training corpus: OK")
    print("Validation corpus: OK")

    print("\n[Test 5] Learning rate schedule")
    initial_lr = get_lr(0, cfg)
    final_lr = get_lr(cfg.max_steps, cfg)

    assert initial_lr > 0
    assert final_lr == cfg.min_lr

    print("Initial LR:", initial_lr)
    print("Final LR:", final_lr)
    print("Learning rate schedule: OK")

    print("\n[Test 6] Model initialization")
    model = JarvisLM(
        vocab_size=cfg.vocab_size,
        d_model=cfg.d_model,
        num_heads=cfg.num_heads,
        num_layers=cfg.num_layers,
        max_seq_len=cfg.max_seq_len,
        dropout_rate=cfg.dropout_rate,
    )

    print("Parameters:", f"{model.count_parameters():,}")
    print("Model initialization: OK")

    print("\n[Test 7] Optimizer initialization")
    optimizer = build_optimizer(model, cfg)

    assert isinstance(optimizer, torch.optim.AdamW)
    print("Optimizer initialization: OK")

    print("\n[Test 8] Forward pass and loss")
    device = get_device()
    model = model.to(device)

    dummy_x = torch.randint(
        low=0,
        high=cfg.vocab_size,
        size=(2, 32),
        dtype=torch.long,
        device=device,
    )

    dummy_y = torch.randint(
        low=0,
        high=cfg.vocab_size,
        size=(2, 32),
        dtype=torch.long,
        device=device,
    )

    logits = model(dummy_x)
    loss = compute_loss(logits, dummy_y)

    assert logits.shape == (2, 32, cfg.vocab_size)
    assert torch.isfinite(loss)

    print("Logits shape:", list(logits.shape))
    print("Loss:", round(loss.item(), 4))
    print("Forward pass and loss: OK")

    print("\n[Test 9] Masked target loss")
    masked_targets = dummy_y.clone()
    masked_targets[:, :8] = -100

    masked_loss = compute_loss(logits, masked_targets)

    assert torch.isfinite(masked_loss)

    print("Masked target loss:", round(masked_loss.item(), 4))
    print("Ignore index (-100): OK")

    print("\n========================================")
    print("ALL TRAINING CONFIGURATION TESTS PASSED")
    print("========================================")
