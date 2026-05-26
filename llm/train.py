"""
train.py
========
Training loop for JarvisLM.

Features:
    - AdamW with selective weight decay (skips biases + LayerNorm parameters)
    - CrossEntropyLoss with correct 3D → 1D tensor reshaping
    - Linear warmup + cosine decay learning rate schedule
    - Gradient clipping to prevent exploding gradients
    - Periodic checkpoint saving (best loss + fixed interval)
    - Automatic device selection (CUDA > MPS > CPU)
    - Per-step and per-epoch metrics logging

References:
    - AdamW             : Loshchilov & Hutter, 2019 (https://arxiv.org/abs/1711.05101)
    - Cosine schedule   : Loshchilov & Hutter, 2017 (SGDR, https://arxiv.org/abs/1608.03983)
    - Grad clipping     : Pascanu et al., 2013 (https://arxiv.org/abs/1211.5063)
    - Weight decay tips : Andrej Karpathy — "minGPT" / "nanoGPT"
"""

import math
import os
import time
from dataclasses import dataclass, field
from typing import Optional

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from dataset import Tokenizer, create_dataloader
from chat_dataset import create_chat_dataloader
from model import JarvisLM


# ──────────────────────────────────────────────────────────────────────────────
# 1. Configuration dataclass
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class TrainConfig:
    """
    Central configuration for a training run.

    Centralising hyper-parameters in a dataclass makes it easy to:
      - Serialise configs alongside checkpoints (torch.save(cfg.__dict__, ...))
      - Sweep hyper-parameters without touching loop logic
      - Pass a single object through the call stack instead of many kwargs

    Model hyper-parameters
    ──────────────────────
    vocab_size   : Must match the tokenizer (50,257 for GPT-2 BPE).
    d_model      : Embedding / hidden dimension.
    num_heads    : Attention heads per block. Must divide d_model.
    num_layers   : Number of TransformerBlock layers.
    max_seq_len  : Context window (tokens). Memory scales as O(seq_len²).
    dropout_rate : Applied throughout the model during training.

    Data hyper-parameters
    ─────────────────────
    train_text / val_text : Raw training and validation strings.
    batch_size            : Sequences per gradient step.

    Optimiser hyper-parameters
    ──────────────────────────
    max_lr          : Peak learning rate (reached after warmup).
    min_lr          : Floor of the cosine decay.
    warmup_steps    : Steps over which LR linearly ramps up from 0 to max_lr.
    max_steps       : Total training steps (epochs × batches_per_epoch).
    weight_decay    : L2 penalty applied only to weight matrices.
    grad_clip       : Max gradient norm (0.0 = disabled).
    betas           : AdamW (β₁, β₂) momentum coefficients.

    Checkpoint hyper-parameters
    ───────────────────────────
    checkpoint_dir  : Directory where .pt files are written.
    save_every      : Save a checkpoint every N steps (0 = only save best).
    log_every       : Print a log line every N steps.
    eval_every      : Evaluate on val_text every N steps.
    eval_iters      : Number of validation batches to average over.
    """

    # ── Model ─────────────────────────────────────────────────────────────────
    vocab_size:   int   = 50_257
    d_model:      int   = 768
    num_heads:    int   = 12
    num_layers:   int   = 12
    max_seq_len:  int   = 1024
    dropout_rate: float = 0.1

    # ── Data ──────────────────────────────────────────────────────────────────
    train_text:  str = ""
    val_text:    str = ""
    batch_size:  int = 8
    num_workers: int = 0        # 0 = main process (required on Windows)

    # ── Optimiser ─────────────────────────────────────────────────────────────
    max_lr:       float       = 3e-4
    min_lr:       float       = 3e-5   # Typically max_lr / 10
    warmup_steps: int         = 100
    max_steps:    int         = 5_000
    weight_decay: float       = 0.1
    grad_clip:    float       = 1.0    # Max gradient L2 norm (GPT-2 used 1.0)
    betas:        tuple       = (0.9, 0.95)

    # ── Checkpointing / logging ────────────────────────────────────────────────
    checkpoint_dir: str = "checkpoints"
    save_every:     int = 500   # Steps; 0 = only save when best val loss improves
    log_every:      int = 10
    eval_every:     int = 250
    eval_iters:     int = 20


# ──────────────────────────────────────────────────────────────────────────────
# 2. Device detection
# ──────────────────────────────────────────────────────────────────────────────

def get_device() -> torch.device:
    """
    Auto-select the best available accelerator.

    Priority:  CUDA  >  MPS (Apple Silicon)  >  CPU

    Returns:
        torch.device: The device to use for training.
    """
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# ──────────────────────────────────────────────────────────────────────────────
# 3. Optimiser — weight decay parameter groups
# ──────────────────────────────────────────────────────────────────────────────

def build_optimizer(model: JarvisLM, cfg: TrainConfig) -> torch.optim.AdamW:
    """
    Construct AdamW with selective weight decay.

    Weight decay (L2 regularisation) is applied ONLY to weight matrices of
    linear layers and embeddings.  It must NOT be applied to:

        - Biases        : They shift activations; penalising them distorts the
                          scale of learned representations for no benefit.
        - LayerNorm γ/β : These are scale/shift parameters, not weights in the
                          usual sense; decaying them degrades normalisation.

    This split was first popularised by the BERT paper and is standard in all
    GPT variants.

    Args:
        model (JarvisLM):    The model whose parameters we are optimising.
        cfg   (TrainConfig): Configuration carrying weight_decay, max_lr, betas.

    Returns:
        torch.optim.AdamW: Configured optimiser with two parameter groups.
    """
    # Collect ALL parameters that require gradients
    all_params = {name: p for name, p in model.named_parameters() if p.requires_grad}

    # Decay: 2-D tensors (weight matrices of nn.Linear, nn.Embedding)
    # No decay: 1-D tensors (biases, LayerNorm γ and β, which are always 1-D)
    decay_params    = [p for _, p in all_params.items() if p.dim() >= 2]
    no_decay_params = [p for _, p in all_params.items() if p.dim() < 2]

    param_groups = [
        {"params": decay_params,    "weight_decay": cfg.weight_decay},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]

    # Count for logging
    n_decay    = sum(p.numel() for p in decay_params)
    n_no_decay = sum(p.numel() for p in no_decay_params)
    print(f"  Optimiser: {n_decay:,} params with weight decay, "
          f"{n_no_decay:,} without")

    return torch.optim.AdamW(
        param_groups,
        lr=cfg.max_lr,
        betas=cfg.betas,
        eps=1e-8,
    )


# ──────────────────────────────────────────────────────────────────────────────
# 4. Learning rate schedule — linear warmup + cosine decay
# ──────────────────────────────────────────────────────────────────────────────

def get_lr(step: int, cfg: TrainConfig) -> float:
    """
    Compute the learning rate for `step` using the GPT-3 schedule:

        Phase 1 — Linear warmup [0, warmup_steps):
            lr = max_lr × (step / warmup_steps)

        Phase 2 — Cosine decay [warmup_steps, max_steps]:
            progress = (step - warmup_steps) / (max_steps - warmup_steps)
            lr = min_lr + 0.5 × (max_lr - min_lr) × (1 + cos(π × progress))

        Phase 3 — Beyond max_steps (fine-tuning or continued training):
            lr = min_lr  (floor)

    Cosine decay is preferred over linear decay because:
        - It is smooth at both ends (zero derivative at start and end)
        - Empirically gives better final perplexity than step / linear schedules
        - It is the schedule used by GPT-2, GPT-3, PaLM, LLaMA

    Args:
        step (int):          Current global training step (0-indexed).
        cfg  (TrainConfig):  Carries warmup_steps, max_steps, max_lr, min_lr.

    Returns:
        float: The learning rate to apply at this step.
    """
    # Phase 1: linear warmup
    if step < cfg.warmup_steps:
        return cfg.max_lr * (step + 1) / cfg.warmup_steps

    # Phase 3: beyond schedule → clamp to min_lr
    if step >= cfg.max_steps:
        return cfg.min_lr

    # Phase 2: cosine decay
    progress = (step - cfg.warmup_steps) / (cfg.max_steps - cfg.warmup_steps)
    cosine_decay = 0.5 * (1.0 + math.cos(math.pi * progress))
    return cfg.min_lr + (cfg.max_lr - cfg.min_lr) * cosine_decay


# ──────────────────────────────────────────────────────────────────────────────
# 5. Loss computation
# ──────────────────────────────────────────────────────────────────────────────

def compute_loss(
    logits:  torch.Tensor,   # [B, S, vocab_size]
    targets: torch.Tensor,   # [B, S]
) -> torch.Tensor:
    """
    Cross-entropy loss for next-token prediction.

    PyTorch's nn.CrossEntropyLoss expects inputs as [N, C] (N samples, C classes)
    and targets as [N].  We flatten the batch and sequence dimensions together:

        logits  : [B, S, V]  →  view(-1, V)  →  [B×S, V]
        targets : [B, S]     →  view(-1)      →  [B×S]

    This is mathematically identical to computing the mean per-token loss across
    all positions and all sequences in the batch.

    Args:
        logits  (torch.Tensor): Raw model output, shape [B, S, vocab_size].
        targets (torch.Tensor): Ground-truth token IDs, shape [B, S].

    Returns:
        torch.Tensor: Scalar mean cross-entropy loss.
    """
    B, S, V = logits.shape
    loss = nn.functional.cross_entropy(
        logits.view(B * S, V),    # [B×S, vocab_size]
        targets.view(B * S),      # [B×S]
        ignore_index = -100,      # Masks prompt tokens (set by ChatDataset)
                                  # and dynamic padding positions in y.
                                  # Also safe for vanilla pretraining where
                                  # no -100 values are present in y.
    )
    return loss


# ──────────────────────────────────────────────────────────────────────────────
# 6. Validation
# ──────────────────────────────────────────────────────────────────────────────

@torch.no_grad()
def estimate_val_loss(
    model:      JarvisLM,
    val_loader: DataLoader,
    device:     torch.device,
    eval_iters: int,
) -> float:
    """
    Estimate validation loss by averaging over `eval_iters` batches.

    Using multiple batches rather than the full validation set is a practical
    trade-off: it gives a stable estimate quickly without stalling training.

    @torch.no_grad() suppresses gradient tracking during evaluation, cutting
    memory use roughly in half and removing all autograd overhead.

    Args:
        model       (JarvisLM):   The model in eval mode.
        val_loader  (DataLoader): Validation data loader.
        device      (torch.device): Target device.
        eval_iters  (int):        Number of batches to average.

    Returns:
        float: Estimated mean validation loss.
    """
    model.eval()
    losses: list[float] = []

    val_iter = iter(val_loader)
    for _ in range(eval_iters):
        try:
            xb, yb = next(val_iter)
        except StopIteration:
            # Restart the iterator if the val set is smaller than eval_iters
            val_iter = iter(val_loader)
            xb, yb = next(val_iter)

        xb, yb = xb.to(device), yb.to(device)
        logits = model(xb)
        loss   = compute_loss(logits, yb)
        losses.append(loss.item())

    model.train()
    return sum(losses) / len(losses)


# ──────────────────────────────────────────────────────────────────────────────
# 7. Checkpointing
# ──────────────────────────────────────────────────────────────────────────────

def save_checkpoint(
    model:      JarvisLM,
    optimizer:  torch.optim.AdamW,
    step:       int,
    val_loss:   float,
    cfg:        TrainConfig,
    filename:   str,
) -> None:
    """
    Save a training checkpoint to disk.

    The checkpoint contains everything needed to resume training exactly:
        - model state dict      (weights)
        - optimizer state dict  (momentum buffers, adaptive LR terms)
        - current step          (for LR schedule reconstruction)
        - val loss              (for best-model tracking)
        - training config       (for reproducibility)

    Args:
        model     (JarvisLM):          The model to save.
        optimizer (torch.optim.AdamW): The optimiser to save.
        step      (int):               Current global step.
        val_loss  (float):             Validation loss at this checkpoint.
        cfg       (TrainConfig):       Full training configuration.
        filename  (str):               Output file path (.pt).
    """
    os.makedirs(cfg.checkpoint_dir, exist_ok=True)
    path = os.path.join(cfg.checkpoint_dir, filename)

    checkpoint = {
        "model_state":     model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "step":            step,
        "val_loss":        val_loss,
        "config":          cfg.__dict__,
    }
    torch.save(checkpoint, path)
    print(f"  [ckpt] Saved -> {path}  (step={step}, val_loss={val_loss:.4f})")


def load_checkpoint(
    path:      str,
    model:     JarvisLM,
    optimizer: Optional[torch.optim.AdamW] = None,
) -> tuple[int, float]:
    """
    Load a checkpoint and restore model (and optionally optimizer) weights.

    Args:
        path      (str):                      Path to a .pt checkpoint file.
        model     (JarvisLM):                 Model to load weights into.
        optimizer (torch.optim.AdamW | None): If provided, restore optimizer state.

    Returns:
        tuple[int, float]: (step, val_loss) at the time of the checkpoint.
    """
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["model_state"])
    if optimizer is not None:
        optimizer.load_state_dict(checkpoint["optimizer_state"])
    step     = checkpoint.get("step", 0)
    val_loss = checkpoint.get("val_loss", float("inf"))
    print(f"  [ckpt] Loaded <- {path}  (step={step}, val_loss={val_loss:.4f})")
    return step, val_loss


# ──────────────────────────────────────────────────────────────────────────────
# 8. Training loop
# ──────────────────────────────────────────────────────────────────────────────

def train(cfg: TrainConfig) -> JarvisLM:
    """
    Full training loop for JarvisLM.

    Per-step flow:
        1. Get next batch (x, y) from the DataLoader
        2. Move tensors to device
        3. Zero gradients
        4. Forward pass  →  logits [B, S, V]
        5. Cross-entropy loss
        6. Backward pass  →  accumulate gradients
        7. Gradient clipping  (prevent exploding gradients)
        8. Update LR via cosine schedule
        9. Optimizer step
        10. Log / checkpoint / evaluate (conditional)

    Args:
        cfg (TrainConfig): Full training and model configuration.

    Returns:
        JarvisLM: The trained model (on the training device, in eval mode).
    """
    # ── Device ────────────────────────────────────────────────────────────────
    device = get_device()
    print(f"\n{'='*65}")
    print(f"  JarvisLM Training")
    print(f"{'='*65}")
    print(f"  Device           : {device}")

    # ── Tokenizer ─────────────────────────────────────────────────────────────
    tokenizer = Tokenizer("gpt2")

    # ── Data loaders ──────────────────────────────────────────────────────────
    train_loader = create_dataloader(
        text        = cfg.train_text,
        tokenizer   = tokenizer,
        max_seq_len = cfg.max_seq_len,
        batch_size  = cfg.batch_size,
        shuffle     = True,
        num_workers = cfg.num_workers,
        pin_memory  = (device.type == "cuda"),
        drop_last   = True,
    )

    # Validation loader — shuffle=False for reproducible evaluation
    has_val = bool(cfg.val_text)
    val_loader: Optional[DataLoader] = None
    if has_val:
        val_loader = create_dataloader(
            text        = cfg.val_text,
            tokenizer   = tokenizer,
            max_seq_len = cfg.max_seq_len,
            batch_size  = cfg.batch_size,
            shuffle     = False,
            num_workers = cfg.num_workers,
            pin_memory  = (device.type == "cuda"),
            drop_last   = False,
        )

    print(f"  Train batches/ep : {len(train_loader):,}")
    if has_val:
        print(f"  Val   batches    : {len(val_loader):,}")

    # ── Model ─────────────────────────────────────────────────────────────────
    model = JarvisLM(
        vocab_size   = cfg.vocab_size,
        d_model      = cfg.d_model,
        num_heads    = cfg.num_heads,
        num_layers   = cfg.num_layers,
        max_seq_len  = cfg.max_seq_len,
        dropout_rate = cfg.dropout_rate,
    ).to(device)
    model.train()

    total_params = model.count_parameters()
    print(f"  Parameters       : {total_params:,}")

    # ── Optimiser ─────────────────────────────────────────────────────────────
    optimizer = build_optimizer(model, cfg)

    # ── Training state ────────────────────────────────────────────────────────
    global_step:  int   = 0
    best_val_loss: float = float("inf")
    train_iter          = iter(train_loader)
    t0                  = time.time()

    print(f"  Max steps        : {cfg.max_steps:,}")
    print(f"  Warmup steps     : {cfg.warmup_steps:,}")
    print(f"  LR [{cfg.min_lr:.2e} → {cfg.max_lr:.2e}]")
    print(f"{'='*65}\n")

    # ──────────────────────────────────────────────────────────────────────────
    # Main loop
    # ──────────────────────────────────────────────────────────────────────────
    while global_step < cfg.max_steps:

        # ── 1. Get next batch — restart iterator at epoch boundary ────────────
        try:
            xb, yb = next(train_iter)
        except StopIteration:
            train_iter = iter(train_loader)
            xb, yb = next(train_iter)

        # ── 2. Move to device ─────────────────────────────────────────────────
        xb = xb.to(device)   # [B, S]  long
        yb = yb.to(device)   # [B, S]  long

        # ── 3. Zero gradients ─────────────────────────────────────────────────
        # set_to_none=True is faster than zero_() — releases memory rather than
        # zeroing it, which can save a full gradient copy on the next backward.
        optimizer.zero_grad(set_to_none=True)

        # ── 4. Forward pass ───────────────────────────────────────────────────
        logits: torch.Tensor = model(xb)   # [B, S, vocab_size]

        # ── 5. Loss ───────────────────────────────────────────────────────────
        loss: torch.Tensor = compute_loss(logits, yb)

        # ── 6. Backward pass ──────────────────────────────────────────────────
        loss.backward()

        # ── 7. Gradient clipping ──────────────────────────────────────────────
        # Clips the global gradient L2 norm to cfg.grad_clip.
        # This prevents a single bad batch from causing a destructive weight update.
        # Must be called AFTER backward() but BEFORE optimizer.step().
        if cfg.grad_clip > 0.0:
            nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)

        # ── 8. Update learning rate ───────────────────────────────────────────
        # Manually set lr on all param groups (no scheduler object needed —
        # get_lr() gives full control over the warmup + cosine curve).
        lr = get_lr(global_step, cfg)
        for group in optimizer.param_groups:
            group["lr"] = lr

        # ── 9. Optimizer step ─────────────────────────────────────────────────
        optimizer.step()
        global_step += 1

        # ── 10a. Logging ──────────────────────────────────────────────────────
        if global_step % cfg.log_every == 0:
            elapsed = time.time() - t0
            tokens_per_sec = (
                cfg.log_every * cfg.batch_size * cfg.max_seq_len / elapsed
            )
            print(
                f"  step {global_step:>6} / {cfg.max_steps}"
                f"  |  loss {loss.item():.4f}"
                f"  |  lr {lr:.2e}"
                f"  |  tok/s {tokens_per_sec:,.0f}"
            )
            t0 = time.time()

        # ── 10b. Validation ───────────────────────────────────────────────────
        if has_val and global_step % cfg.eval_every == 0:
            val_loss = estimate_val_loss(model, val_loader, device, cfg.eval_iters)
            print(f"\n  [eval] step {global_step}  val_loss={val_loss:.4f}  "
                  f"{'(new best!)' if val_loss < best_val_loss else ''}")

            # Save best model
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                save_checkpoint(
                    model, optimizer, global_step, val_loss, cfg,
                    filename="best_model.pt",
                )
            model.train()

        # ── 10c. Periodic checkpoint ──────────────────────────────────────────
        if cfg.save_every > 0 and global_step % cfg.save_every == 0:
            save_checkpoint(
                model, optimizer, global_step,
                val_loss=loss.item(),   # Use train loss if no val set
                cfg=cfg,
                filename=f"ckpt_step_{global_step:06d}.pt",
            )

    # ── End of training ───────────────────────────────────────────────────────
    print(f"\n{'='*65}")
    print(f"  Training complete — {global_step:,} steps")
    print(f"{'='*65}")

    # Save final model
    save_checkpoint(
        model, optimizer, global_step,
        val_loss=best_val_loss,
        cfg=cfg,
        filename="final_model.pt",
    )

    model.eval()
    return model


# ──────────────────────────────────────────────────────────────────────────────
# 9. Instruction-tuning entry point
# ──────────────────────────────────────────────────────────────────────────────

def train_chat(
    jsonl_path:     str,
    cfg:            TrainConfig,
    val_jsonl_path: Optional[str] = None,
) -> JarvisLM:
    """
    Instruction-tuning training loop for JarvisLM.

    Identical to train() in every respect EXCEPT the data source:
        - train()      reads raw text via create_dataloader (pretraining)
        - train_chat() reads JSONL via create_chat_dataloader (instruction tuning)

    The (x, y) batch shapes emitted by create_chat_dataloader are identical
    to those from create_dataloader, so the entire optimizer / scheduler /
    checkpoint / logging logic below is shared verbatim.

    Loss masking works transparently:
        compute_loss() calls F.cross_entropy(..., ignore_index=-100)
        ChatDataset sets y = -100 for all prompt positions, so only the
        assistant response tokens contribute to the gradient.

    Args:
        jsonl_path     (str):         Path to the training .jsonl file.
        cfg            (TrainConfig): Full model + optimiser config.
        val_jsonl_path (str | None):  Optional validation .jsonl file.

    Returns:
        JarvisLM: Trained model in eval mode, on the training device.
    """
    device = get_device()
    print(f"\n{'='*65}")
    print(f"  JarvisLM Instruction Tuning")
    print(f"{'='*65}")
    print(f"  Device           : {device}")
    print(f"  JSONL            : {jsonl_path}")

    # ── Data loaders ──────────────────────────────────────────────────────────
    train_loader = create_chat_dataloader(
        jsonl_path  = jsonl_path,
        max_seq_len = cfg.max_seq_len,
        batch_size  = cfg.batch_size,
        shuffle     = True,
        num_workers = cfg.num_workers,
        pin_memory  = (device.type == "cuda"),
        drop_last   = True,
    )

    has_val = bool(val_jsonl_path)
    val_loader: Optional[DataLoader] = None
    if has_val:
        val_loader = create_chat_dataloader(
            jsonl_path  = val_jsonl_path,
            max_seq_len = cfg.max_seq_len,
            batch_size  = cfg.batch_size,
            shuffle     = False,
            num_workers = cfg.num_workers,
            pin_memory  = (device.type == "cuda"),
            drop_last   = False,
        )

    print(f"  Train batches/ep : {len(train_loader):,}")
    if has_val:
        print(f"  Val   batches    : {len(val_loader):,}")

    # ── Model ─────────────────────────────────────────────────────────────────
    model = JarvisLM(
        vocab_size   = cfg.vocab_size,
        d_model      = cfg.d_model,
        num_heads    = cfg.num_heads,
        num_layers   = cfg.num_layers,
        max_seq_len  = cfg.max_seq_len,
        dropout_rate = cfg.dropout_rate,
    ).to(device)
    model.train()
    print(f"  Parameters       : {model.count_parameters():,}")

    # ── Optimiser ─────────────────────────────────────────────────────────────
    optimizer = build_optimizer(model, cfg)

    # ── Training state ────────────────────────────────────────────────────────
    global_step:   int   = 0
    best_val_loss: float = float("inf")
    train_iter           = iter(train_loader)
    t0                   = time.time()

    print(f"  Max steps        : {cfg.max_steps:,}")
    print(f"  Warmup steps     : {cfg.warmup_steps:,}")
    print(f"  LR [{cfg.min_lr:.2e} -> {cfg.max_lr:.2e}]")
    print(f"{'='*65}\n")

    while global_step < cfg.max_steps:

        try:
            xb, yb = next(train_iter)
        except StopIteration:
            train_iter = iter(train_loader)
            xb, yb = next(train_iter)

        xb = xb.to(device)
        yb = yb.to(device)

        optimizer.zero_grad(set_to_none=True)
        logits: torch.Tensor = model(xb)
        loss:   torch.Tensor = compute_loss(logits, yb)   # -100 masked automatically
        loss.backward()

        if cfg.grad_clip > 0.0:
            nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)

        lr = get_lr(global_step, cfg)
        for group in optimizer.param_groups:
            group["lr"] = lr

        optimizer.step()
        global_step += 1

        if global_step % cfg.log_every == 0:
            elapsed = time.time() - t0
            # Active tokens = non-masked positions only (more meaningful metric)
            active_tokens = (yb != -100).sum().item()
            tok_per_s = active_tokens * cfg.log_every / max(elapsed, 1e-6)
            print(
                f"  step {global_step:>6} / {cfg.max_steps}"
                f"  |  loss {loss.item():.4f}"
                f"  |  lr {lr:.2e}"
                f"  |  active tok/s {tok_per_s:,.0f}"
            )
            t0 = time.time()

        if has_val and global_step % cfg.eval_every == 0:
            val_loss = estimate_val_loss(model, val_loader, device, cfg.eval_iters)
            print(f"\n  [eval] step {global_step}  val_loss={val_loss:.4f}  "
                  f"{'(new best!)' if val_loss < best_val_loss else ''}")
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                save_checkpoint(model, optimizer, global_step, val_loss, cfg,
                                filename="best_chat_model.pt")
            model.train()

        if cfg.save_every > 0 and global_step % cfg.save_every == 0:
            save_checkpoint(model, optimizer, global_step, loss.item(), cfg,
                            filename=f"chat_ckpt_step_{global_step:06d}.pt")

    print(f"\n{'='*65}")
    print(f"  Instruction tuning complete — {global_step:,} steps")
    print(f"{'='*65}")
    save_checkpoint(model, optimizer, global_step, best_val_loss, cfg,
                    filename="final_chat_model.pt")
    model.eval()
    return model


# ──────────────────────────────────────────────────────────────────────────────
# Smoke-test  (run: python train.py)
# ──────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import textwrap

    torch.manual_seed(0)

    # ── Tiny corpus (for fast verification — not real training) ───────────────
    SAMPLE = textwrap.dedent("""\
        The quick brown fox jumps over the lazy dog.
        To be, or not to be, that is the question.
        It was the best of times, it was the worst of times.
        In the beginning there was light, and it was good.
        All happy families are alike; every unhappy family is unhappy in its own way.
        Call me Ishmael. Some years ago I went to sea.
        It is a truth universally acknowledged that a single man must want a wife.
    """) * 80   # Enough tokens for a few hundred steps at seq_len=32

    HALF = len(SAMPLE) // 2

    cfg = TrainConfig(
        # ── Tiny model (fast smoke-test) ──────────────────────────────────────
        vocab_size   = 50_257,
        d_model      = 128,
        num_heads    = 4,
        num_layers   = 2,
        max_seq_len  = 32,
        dropout_rate = 0.1,

        # ── Data ──────────────────────────────────────────────────────────────
        train_text   = SAMPLE[:HALF],
        val_text     = SAMPLE[HALF:],
        batch_size   = 8,
        num_workers  = 0,

        # ── Schedule ──────────────────────────────────────────────────────────
        max_lr       = 3e-4,
        min_lr       = 3e-5,
        warmup_steps = 10,
        max_steps    = 50,   # Just enough to verify the full pipeline
        weight_decay = 0.1,
        grad_clip    = 1.0,
        betas        = (0.9, 0.95),

        # ── Checkpointing ─────────────────────────────────────────────────────
        checkpoint_dir = "e:/JARVIS/llm/checkpoints",
        save_every     = 25,
        log_every      = 5,
        eval_every     = 20,
        eval_iters     = 5,
    )

    # ── Run training ──────────────────────────────────────────────────────────
    model = train(cfg)

    # ── Quick generation sanity check ─────────────────────────────────────────
    from generate import generate

    device   = get_device()
    tokenizer = Tokenizer("gpt2")
    prompt   = "The quick brown"
    tok_ids  = tokenizer.encode(prompt)
    idx      = torch.tensor([tok_ids], dtype=torch.long, device=device)

    print(f"\n  Prompt : {repr(prompt)}")
    out = generate(model, idx, max_new_tokens=20, temperature=0.8, top_k=50)
    decoded = tokenizer.decode(out[0].tolist())
    print(f"  Output : {repr(decoded)}")
    print()
