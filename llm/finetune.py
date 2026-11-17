
"""
finetune.py
===========
Instruction fine-tuning pipeline for JarvisLM.

Uses the latest compatible Turkish pretrained checkpoint
and a small instruction dataset.
"""

import random
from pathlib import Path
from typing import Any

import torch

from tokenizer import JarvisTokenizer
from train import TrainConfig, train_chat


# ============================================================
# PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

TOKENIZER_PATH = BASE_DIR / "tokenizer" / "tokenizer.json"

TRAIN_DATA = BASE_DIR / "data" / "jarvis_train.jsonl"
VAL_DATA = BASE_DIR / "data" / "jarvis_val.jsonl"

PRETRAINED_CHECKPOINT = (
    BASE_DIR
    / "checkpoints"
    / "turkish_pretraining_continued"
    / "best_model.pt"
)

OUTPUT_DIR = BASE_DIR / "checkpoints" / "chat_finetuning"


# ============================================================
# CONFIGURATION
# ============================================================

SEED = 42

BATCH_SIZE = 2

MAX_LR = 2e-5
MIN_LR = 5e-6

WARMUP_STEPS = 10
MAX_STEPS = 300

WEIGHT_DECAY = 0.1
GRAD_CLIP = 1.0

SAVE_EVERY = 100
LOG_EVERY = 10
EVAL_EVERY = 25
EVAL_ITERS = 15


# ============================================================
# REPRODUCIBILITY
# ============================================================

def set_seed(seed: int = SEED) -> None:
    """Set random seeds for reproducibility."""

    random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ============================================================
# FILE VALIDATION
# ============================================================

def validate_file(path: Path, description: str) -> None:
    """Ensure that a required file exists and is not empty."""

    if not path.is_file():
        raise FileNotFoundError(
            f"{description} not found: {path}"
        )

    if path.stat().st_size == 0:
        raise ValueError(
            f"{description} is empty: {path}"
        )


def validate_required_files() -> None:
    """Validate all files required for fine-tuning."""

    validate_file(TOKENIZER_PATH, "Tokenizer")
    validate_file(TRAIN_DATA, "Training dataset")
    validate_file(VAL_DATA, "Validation dataset")
    validate_file(PRETRAINED_CHECKPOINT, "Pretrained checkpoint")


# ============================================================
# TOKENIZER VALIDATION
# ============================================================

def load_and_validate_tokenizer() -> tuple[JarvisTokenizer, int]:
    """Load tokenizer and validate its special token IDs."""

    tokenizer = JarvisTokenizer.from_file(
        str(TOKENIZER_PATH)
    )

    vocab_size = tokenizer.get_vocab_size()

    if vocab_size <= 0:
        raise ValueError(
            "Tokenizer vocabulary size must be positive."
        )

    eos_token_id = tokenizer.eos_token_id
    pad_token_id = tokenizer.pad_token_id

    if not isinstance(eos_token_id, int):
        raise TypeError("EOS token ID must be an integer.")

    if not isinstance(pad_token_id, int):
        raise TypeError("PAD token ID must be an integer.")

    if not 0 <= eos_token_id < vocab_size:
        raise ValueError(f"Invalid EOS token ID: {eos_token_id}")

    if not 0 <= pad_token_id < vocab_size:
        raise ValueError(f"Invalid PAD token ID: {pad_token_id}")

    if eos_token_id == pad_token_id:
        raise ValueError(
            "EOS and PAD token IDs must be different."
        )

    print("\nTokenizer validation: OK")
    print(f"  Vocabulary size : {vocab_size:,}")
    print(f"  EOS token ID    : {eos_token_id}")
    print(f"  PAD token ID    : {pad_token_id}")

    return tokenizer, vocab_size


# ============================================================
# CHECKPOINT VALIDATION
# ============================================================

def load_checkpoint_config(
    checkpoint_path: Path,
    expected_vocab_size: int,
) -> dict[str, Any]:
    """Load checkpoint metadata and validate compatibility."""

    checkpoint = torch.load(
        str(checkpoint_path),
        map_location="cpu",
        weights_only=False,
    )

    if not isinstance(checkpoint, dict):
        raise TypeError(
            "Invalid checkpoint format: expected a dictionary."
        )

    if "model_state" not in checkpoint:
        raise KeyError(
            "Checkpoint does not contain model_state."
        )

    model_state = checkpoint["model_state"]

    if not isinstance(model_state, dict) or not model_state:
        raise TypeError(
            "Checkpoint model_state must be a non-empty dictionary."
        )

    config = checkpoint.get("config")

    if not isinstance(config, dict):
        raise TypeError(
            "Checkpoint config must be a dictionary."
        )

    required_keys = (
        "vocab_size",
        "d_model",
        "num_heads",
        "num_layers",
        "max_seq_len",
        "dropout_rate",
    )

    missing_keys = [
        key for key in required_keys if key not in config
    ]

    if missing_keys:
        raise KeyError(
            f"Checkpoint config is missing: {missing_keys}"
        )

    model_config = {
        "vocab_size": int(config["vocab_size"]),
        "d_model": int(config["d_model"]),
        "num_heads": int(config["num_heads"]),
        "num_layers": int(config["num_layers"]),
        "max_seq_len": int(config["max_seq_len"]),
        "dropout_rate": float(config["dropout_rate"]),
    }

    if model_config["vocab_size"] != expected_vocab_size:
        raise ValueError(
            "Tokenizer/checkpoint vocabulary mismatch: "
            f"checkpoint={model_config['vocab_size']}, "
            f"tokenizer={expected_vocab_size}"
        )

    if model_config["d_model"] <= 0:
        raise ValueError("Checkpoint d_model must be positive.")

    if model_config["num_heads"] <= 0:
        raise ValueError("Checkpoint num_heads must be positive.")

    if model_config["num_layers"] <= 0:
        raise ValueError("Checkpoint num_layers must be positive.")

    if model_config["max_seq_len"] < 2:
        raise ValueError(
            "Checkpoint max_seq_len must be at least 2."
        )

    if model_config["d_model"] % model_config["num_heads"] != 0:
        raise ValueError(
            "Checkpoint d_model must be divisible by num_heads."
        )

    if not 0.0 <= model_config["dropout_rate"] < 1.0:
        raise ValueError(
            "Checkpoint dropout_rate must be in [0, 1)."
        )

    print("\nCheckpoint compatibility: OK")

    for key, value in model_config.items():
        print(f"  {key:<15}: {value}")

    checkpoint_step = checkpoint.get("step", "unknown")
    print(f"  {'checkpoint step':<15}: {checkpoint_step}")

    return model_config


# ============================================================
# TRAINING CONFIGURATION
# ============================================================

def build_train_config(
    model_config: dict[str, Any],
    vocab_size: int,
) -> TrainConfig:
    """Build fine-tuning configuration from pretrained architecture."""

    return TrainConfig(
        # Model
        vocab_size=vocab_size,
        d_model=model_config["d_model"],
        num_heads=model_config["num_heads"],
        num_layers=model_config["num_layers"],
        max_seq_len=model_config["max_seq_len"],
        dropout_rate=model_config["dropout_rate"],

        # Tokenizer
        tokenizer_path=str(TOKENIZER_PATH),

        # Data
        batch_size=BATCH_SIZE,
        num_workers=0,

        # Optimizer
        max_lr=MAX_LR,
        min_lr=MIN_LR,
        warmup_steps=WARMUP_STEPS,
        max_steps=MAX_STEPS,
        weight_decay=WEIGHT_DECAY,
        grad_clip=GRAD_CLIP,
        betas=(0.9, 0.95),

        # Checkpointing
        checkpoint_dir=str(OUTPUT_DIR),
        save_every=SAVE_EVERY,
        log_every=LOG_EVERY,
        eval_every=EVAL_EVERY,
        eval_iters=EVAL_ITERS,

        # Initialize from pretrained model
        resume_from=None,
        pretrained_from=str(PRETRAINED_CHECKPOINT),
    )


# ============================================================
# MAIN
# ============================================================

def main() -> None:
    """Run the JarvisLM instruction fine-tuning pipeline."""

    set_seed()

    print()
    print("=" * 65)
    print("JARVISLM INSTRUCTION FINE-TUNING")
    print("=" * 65)

    print("\n[1] File validation")
    validate_required_files()
    print("Required files: OK")

    print("\n[2] Tokenizer validation")
    _, vocab_size = load_and_validate_tokenizer()

    print("\n[3] Pretrained checkpoint validation")
    model_config = load_checkpoint_config(
        checkpoint_path=PRETRAINED_CHECKPOINT,
        expected_vocab_size=vocab_size,
    )

    print("\n[4] Training configuration")
    cfg = build_train_config(
        model_config=model_config,
        vocab_size=vocab_size,
    )

    print(f"Tokenizer          : {TOKENIZER_PATH}")
    print(f"Training data      : {TRAIN_DATA}")
    print(f"Validation data    : {VAL_DATA}")
    print(f"Pretrained model   : {PRETRAINED_CHECKPOINT}")
    print(f"Output directory   : {OUTPUT_DIR}")

    print()
    print(f"Model dimension    : {cfg.d_model}")
    print(f"Attention heads    : {cfg.num_heads}")
    print(f"Transformer layers : {cfg.num_layers}")
    print(f"Sequence length    : {cfg.max_seq_len}")
    print(f"Vocabulary size    : {cfg.vocab_size}")
    print(f"Batch size         : {cfg.batch_size}")
    print(f"Learning rate      : {cfg.max_lr}")
    print(f"Minimum LR         : {cfg.min_lr}")
    print(f"Warmup steps       : {cfg.warmup_steps}")
    print(f"Fine-tuning steps  : {cfg.max_steps}")
    print(f"Evaluation interval: {cfg.eval_every}")
    print(f"Evaluation batches : {cfg.eval_iters}")

    print("=" * 65)

    model = train_chat(
        jsonl_path=str(TRAIN_DATA),
        val_jsonl_path=str(VAL_DATA),
        cfg=cfg,
    )

    print()
    print("=" * 65)
    print("FINE-TUNING COMPLETED")
    print("=" * 65)

    print(f"Model parameters: {model.count_parameters():,}")
    print(f"Checkpoints saved in: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
