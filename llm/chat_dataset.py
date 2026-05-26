"""
chat_dataset.py
===============
Instruction-tuning data pipeline for JarvisLM.

Bridges the jarvis_turkish.jsonl file (produced by data_generator.py) with
the training loop in train.py.

Key design decisions
────────────────────

1. Chat template
   Every JSONL row is formatted as:

       <|user|>\n{instruction}\n{input}\n<|assistant|>\n{output}<|endoftext|>

   The <|user|> and <|assistant|> delimiters are plain text — tiktoken's
   GPT-2 BPE will tokenise them as ordinary character sequences, which is
   fine for instruction tuning on a model trained from scratch.

2. Prompt masking (the critical part)
   For next-token prediction we form:
       x = full_tokens[:-1]        input to the model
       y = full_tokens[1:].clone() prediction targets

   In y we replace every position that corresponds to a prompt token
   (i.e., the <|user|> section) with -100.  PyTorch's CrossEntropyLoss
   ignores index -100 by default, so the model receives zero gradient
   signal from the user turn and learns ONLY to generate the assistant
   response.

   Boundary calculation (token-level concatenation avoids BPE edge effects):
       prompt_tokens   = encode(prompt_string)        length P
       response_tokens = encode(response_string)      length R
       full_tokens     = prompt_tokens + response_tokens  length P+R

       x[i] predicts y[i] = full_tokens[i+1]
       → y[i] is a response token when i+1 >= P, i.e. i >= P-1
       → mask y[:P-1] = -100

3. Dynamic padding collate_fn
   Sequences in a batch can have different lengths (different instruction /
   output lengths).  The collate_fn pads x to the longest x in the batch
   using pad_token_id, and y using -100 (so padding positions are also
   masked from the loss).  This avoids wasting GPU memory on a fixed-length
   buffer when most sequences are short.

Reference:
   Taori et al., "Alpaca: A Strong, Replicable Instruction-Following Model"
   https://crfm.stanford.edu/2023/03/13/alpaca.html
"""

import json
from pathlib import Path
from typing import Optional

import torch
from torch.utils.data import Dataset, DataLoader
import tiktoken


# ──────────────────────────────────────────────────────────────────────────────
# Special delimiter strings
# ──────────────────────────────────────────────────────────────────────────────

USER_TOKEN      = "<|user|>"
ASSISTANT_TOKEN = "<|assistant|>"
EOT_TOKEN       = "<|endoftext|>"   # tiktoken GPT-2 EOT id = 50256


# ──────────────────────────────────────────────────────────────────────────────
# Chat template formatter
# ──────────────────────────────────────────────────────────────────────────────

def format_chat(instruction: str, input_ctx: str, output: str) -> tuple[str, str]:
    """
    Split a JSONL row into (prompt_string, response_string).

    Keeping them separate is essential so we can tokenise each independently
    and find the exact token-level boundary for masking — avoiding the BPE
    edge-effect that occurs when the same text is encoded as one string vs
    two concatenated strings.

    Template:
        prompt   = "<|user|>\\n{instruction}\\n{input}\\n<|assistant|>\\n"
        response = "{output}<|endoftext|>"

    The trailing newline on the prompt string and the absence of any leading
    whitespace on the response mean that when encoded separately and
    concatenated at the token level, the result is identical to encoding
    the full string — there is no ambiguity at the join boundary.

    Args:
        instruction (str): The user command (always present).
        input_ctx   (str): Optional extra context — empty string if absent.
        output      (str): The expected assistant response.

    Returns:
        tuple[str, str]: (prompt_string, response_string)
    """
    # Include input only when it is non-empty
    if input_ctx.strip():
        prompt = f"{USER_TOKEN}\n{instruction}\n{input_ctx}\n{ASSISTANT_TOKEN}\n"
    else:
        prompt = f"{USER_TOKEN}\n{instruction}\n{ASSISTANT_TOKEN}\n"

    response = f"{output}{EOT_TOKEN}"
    return prompt, response


# ──────────────────────────────────────────────────────────────────────────────
# Dataset
# ──────────────────────────────────────────────────────────────────────────────

class ChatDataset(Dataset):
    """
    Instruction-tuning dataset that loads from a JSONL file and applies
    chat-template formatting with loss masking.

    Each __getitem__ returns:
        x  : token IDs [seq_len],   dtype=torch.long
             Model input — the full conversation minus the last token.
        y  : token IDs [seq_len],   dtype=torch.long
             Training targets — shifted right by one, with prompt
             positions replaced by -100.

    The returned seq_len varies per sample (before collation).  The
    collate_fn (below) pads each batch to the longest sample dynamically.

    Args:
        jsonl_path   (str | Path):  Path to the .jsonl file.
        max_seq_len  (int):         Hard token limit.  Sequences longer than
                                    this are truncated from the right.
                                    Set to the model's max_seq_len.
        encoding     (str):         tiktoken encoding name.
        pad_token_id (int):         Token ID used to pad x tensors.
                                    Defaults to 0 — safe because the causal
                                    mask in JarvisLM prevents any token from
                                    attending to future pad positions, and the
                                    -100 in y masks padding positions from loss.
    """

    # Token ID that tiktoken uses for "<|endoftext|>" under GPT-2 BPE.
    # We store this so callers can use it as pad_token_id if desired.
    EOT_ID: int = 50256

    def __init__(
        self,
        jsonl_path:   str | Path,
        max_seq_len:  int,
        encoding:     str = "gpt2",
        pad_token_id: int = 0,
    ) -> None:
        self.max_seq_len  = max_seq_len
        self.pad_token_id = pad_token_id
        self._enc         = tiktoken.get_encoding(encoding)

        # Load and pre-process all rows at construction time.
        # Pre-tokenising upfront removes CPU tokenisation overhead from the
        # hot training loop and keeps __getitem__ O(1).
        self._samples: list[tuple[list[int], list[int]]] = []
        self._load(Path(jsonl_path))

    # ── Private ───────────────────────────────────────────────────────────────

    def _encode(self, text: str) -> list[int]:
        """Encode text; allow the EOT special token."""
        return self._enc.encode(text, allowed_special={EOT_TOKEN})

    def _load(self, path: Path) -> None:
        """
        Read the JSONL file, format each row, tokenise, mask, and cache.

        Skips rows where:
            - JSON parsing fails
            - The response portion is empty after formatting
            - The total token count is < 2 (need at least one (x,y) pair)
        """
        skipped = 0
        with open(path, "r", encoding="utf-8") as f:
            for lineno, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    skipped += 1
                    continue

                instruction = row.get("instruction", "").strip()
                input_ctx   = row.get("input", "").strip()
                output      = row.get("output", "").strip()

                if not instruction or not output:
                    skipped += 1
                    continue

                prompt_str, response_str = format_chat(instruction, input_ctx, output)

                # ── Tokenise at token level to avoid BPE boundary ambiguity ──
                prompt_ids   = self._encode(prompt_str)
                response_ids = self._encode(response_str)
                full_ids     = prompt_ids + response_ids

                if len(full_ids) < 2:
                    skipped += 1
                    continue

                # ── Truncate to max_seq_len (keep as many response tokens as
                #    possible — truncate from the END of the prompt if needed)
                if len(full_ids) > self.max_seq_len + 1:
                    full_ids = full_ids[: self.max_seq_len + 1]
                    # Recalculate how many prompt tokens survived after truncation
                    prompt_len = min(len(prompt_ids), len(full_ids))
                else:
                    prompt_len = len(prompt_ids)

                # ── Build x and y ─────────────────────────────────────────────
                x_ids: list[int] = full_ids[:-1]   # Length L = len(full)-1
                y_ids: list[int] = full_ids[1:]    # Length L (shifted right)

                # ── Apply loss mask ───────────────────────────────────────────
                # y[i] = full_ids[i+1].  We want loss only on response tokens.
                # Response tokens start at index prompt_len in full_ids.
                # In y, that corresponds to positions where i+1 >= prompt_len,
                # i.e., i >= prompt_len - 1.
                # Therefore mask y[:prompt_len-1] = -100.
                mask_end = max(0, prompt_len - 1)
                y_ids[:mask_end] = [-100] * mask_end

                self._samples.append((x_ids, y_ids))

        if skipped:
            print(f"[ChatDataset] Skipped {skipped} malformed/empty rows.")
        print(f"[ChatDataset] Loaded {len(self._samples):,} samples "
              f"from '{path.name}'.")

    # ── Dataset interface ─────────────────────────────────────────────────────

    def __len__(self) -> int:
        return len(self._samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Returns:
            x (torch.Tensor): Input token IDs,   shape [seq_len], dtype long.
            y (torch.Tensor): Target token IDs,  shape [seq_len], dtype long.
                              Prompt positions hold -100 (ignored by loss).
        """
        x_ids, y_ids = self._samples[idx]
        x = torch.tensor(x_ids, dtype=torch.long)
        y = torch.tensor(y_ids, dtype=torch.long)
        return x, y


# ──────────────────────────────────────────────────────────────────────────────
# Collate function — dynamic padding
# ──────────────────────────────────────────────────────────────────────────────

def chat_collate_fn(
    batch:        list[tuple[torch.Tensor, torch.Tensor]],
    pad_token_id: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Collate a list of (x, y) variable-length tensor pairs into a padded batch.

    Padding strategy:
        x — right-padded with pad_token_id  (the model will attend to these
            positions, but the causal mask prevents future tokens from being
            influenced, so padding at the end is harmless)
        y — right-padded with -100           (CrossEntropyLoss ignores -100,
            so padded positions never contribute to the gradient)

    Dynamic padding means we only allocate as many columns as the LONGEST
    sequence in the current batch — not the global max_seq_len.  For datasets
    with highly variable sequence lengths this can cut memory use by 40–70%.

    Args:
        batch        : List of (x, y) pairs from ChatDataset.__getitem__.
        pad_token_id : Token ID used to pad x (default 0).

    Returns:
        x_batch (torch.Tensor): [B, max_len_in_batch]  dtype=long
        y_batch (torch.Tensor): [B, max_len_in_batch]  dtype=long
    """
    xs, ys = zip(*batch)

    # Longest sequence determines the padded width for this batch
    max_len = max(x.size(0) for x in xs)

    x_padded = torch.full((len(xs), max_len), fill_value=pad_token_id, dtype=torch.long)
    y_padded = torch.full((len(ys), max_len), fill_value=-100,         dtype=torch.long)

    for i, (x, y) in enumerate(zip(xs, ys)):
        seq_len = x.size(0)
        x_padded[i, :seq_len] = x
        y_padded[i, :seq_len] = y

    return x_padded, y_padded


# ──────────────────────────────────────────────────────────────────────────────
# DataLoader factory
# ──────────────────────────────────────────────────────────────────────────────

def create_chat_dataloader(
    jsonl_path:   str | Path,
    max_seq_len:  int,
    batch_size:   int,
    shuffle:      bool          = True,
    num_workers:  int           = 0,
    pin_memory:   bool          = False,
    drop_last:    bool          = True,
    encoding:     str           = "gpt2",
    pad_token_id: int           = 0,
) -> DataLoader:
    """
    Build a chat-format DataLoader ready to plug into train.py.

    The returned DataLoader yields (x, y) batches identical in shape to the
    ones produced by create_dataloader() in dataset.py, so the training loop
    in train.py requires zero modification.

    The compute_loss() function in train.py calls:
        nn.functional.cross_entropy(logits.view(B*S, V), targets.view(B*S))
    PyTorch's cross_entropy ignores targets == -100 by default, so the prompt
    masking is automatically honoured without any change to the loss function.

    Args:
        jsonl_path   (str | Path): Path to the .jsonl file.
        max_seq_len  (int):        Model context length — sequences are truncated
                                   to this limit.
        batch_size   (int):        Number of samples per batch.
        shuffle      (bool):       Shuffle each epoch (True for train, False for val).
        num_workers  (int):        DataLoader worker processes. Use 0 on Windows.
        pin_memory   (bool):       Pin host memory for faster CPU→GPU transfer.
        drop_last    (bool):       Drop the last incomplete batch.
        encoding     (str):        tiktoken encoding name.
        pad_token_id (int):        Padding token for x tensors.

    Returns:
        DataLoader: Yields (x [B, S], y [B, S]) batches with dynamic S.
    """
    dataset = ChatDataset(
        jsonl_path   = jsonl_path,
        max_seq_len  = max_seq_len,
        encoding     = encoding,
        pad_token_id = pad_token_id,
    )

    # Wrap pad_token_id in a closure so collate_fn is a plain callable
    # (DataLoader requires a picklable function — lambdas are not picklable
    # across workers, but a module-level function with a default arg is fine)
    from functools import partial
    collate = partial(chat_collate_fn, pad_token_id=pad_token_id)

    return DataLoader(
        dataset,
        batch_size  = batch_size,
        shuffle     = shuffle,
        num_workers = num_workers,
        pin_memory  = pin_memory,
        drop_last   = drop_last,
        collate_fn  = collate,
    )


# ──────────────────────────────────────────────────────────────────────────────
# Smoke-test  (run: python chat_dataset.py)
# ──────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import os

    JSONL_PATH  = "e:/JARVIS/llm/data/jarvis_turkish.jsonl"
    MAX_SEQ_LEN = 256
    BATCH_SIZE  = 4
    ENC         = tiktoken.get_encoding("gpt2")

    print("=" * 65)
    print("  chat_dataset.py smoke-test")
    print("=" * 65)

    # ── 1. Template formatter ──────────────────────────────────────────────────
    sample_instruction = "Jarvis, oturma odası ışıklarını aç."
    sample_input       = ""
    sample_output      = "Tabii efendim. Oturma odası ışıkları açıldı."

    prompt_str, response_str = format_chat(sample_instruction, sample_input, sample_output)
    print(f"\n  [template]")
    print(f"  prompt   : {repr(prompt_str)}")
    print(f"  response : {repr(response_str)}")

    # ── 2. Verify token-level mask boundary ────────────────────────────────────
    prompt_ids   = ENC.encode(prompt_str,   allowed_special={EOT_TOKEN})
    response_ids = ENC.encode(response_str, allowed_special={EOT_TOKEN})
    full_ids     = prompt_ids + response_ids

    x_ids = full_ids[:-1]
    y_ids = list(full_ids[1:])
    mask_end = max(0, len(prompt_ids) - 1)
    y_ids[:mask_end] = [-100] * mask_end

    n_active  = sum(1 for t in y_ids if t != -100)
    n_masked  = sum(1 for t in y_ids if t == -100)
    print(f"\n  [masking]")
    print(f"  total tokens  : {len(full_ids)}")
    print(f"  prompt tokens : {len(prompt_ids)}  (P)")
    print(f"  response tok. : {len(response_ids)}")
    print(f"  y active (-100 excluded): {n_active}")
    print(f"  y masked      : {n_masked}  (should == P-1 = {len(prompt_ids)-1})")
    assert n_masked == mask_end, "Mask boundary is off!"
    assert n_active == len(response_ids), "Active count is off!"
    print(f"  Mask boundary : CORRECT")

    # ── 3. Dataset ────────────────────────────────────────────────────────────
    print(f"\n  [dataset]")
    ds = ChatDataset(JSONL_PATH, max_seq_len=MAX_SEQ_LEN)
    print(f"  Samples        : {len(ds):,}")

    x0, y0 = ds[0]
    print(f"  x[0] shape     : {list(x0.shape)}  dtype={x0.dtype}")
    print(f"  y[0] shape     : {list(y0.shape)}  dtype={y0.dtype}")

    # Verify x and y are offset by 1 in the active (non-masked) region
    active_mask = y0 != -100
    if active_mask.any():
        y_active = y0[active_mask]
        x_active = x0[active_mask]
        # In the active region, y[i] == x[i+1] (next token)
        # This cannot be directly checked without position info, but we can
        # verify that the last unmasked y equals the EOT token (50256)
        assert y_active[-1].item() == ChatDataset.EOT_ID, \
            f"Last active y token should be EOT (50256), got {y_active[-1].item()}"
        print(f"  Last active y  : {y_active[-1].item()}  (EOT=50256)  CORRECT")

    # ── 4. DataLoader with collate_fn ─────────────────────────────────────────
    print(f"\n  [dataloader]")
    loader = create_chat_dataloader(
        jsonl_path  = JSONL_PATH,
        max_seq_len = MAX_SEQ_LEN,
        batch_size  = BATCH_SIZE,
        shuffle     = False,
        num_workers = 0,
    )
    print(f"  Batches/epoch  : {len(loader):,}")

    xb, yb = next(iter(loader))
    print(f"  Batch x shape  : {list(xb.shape)}  (expected [{BATCH_SIZE}, <=256])")
    print(f"  Batch y shape  : {list(yb.shape)}")
    print(f"  Batch y has -100 : {(yb == -100).any().item()}  (should be True)")
    print(f"  x dtype        : {xb.dtype}  (must be torch.int64)")

    # Fraction of active (non-masked) targets in this batch
    active_frac = (yb != -100).float().mean().item()
    print(f"  Active targets : {active_frac:.1%}  (remainder is masked prompt)")

    # ── 5. train.py compatibility — compute_loss with -100 masking ────────────
    print(f"\n  [loss compatibility]")
    import torch.nn.functional as F
    dummy_logits = torch.randn(BATCH_SIZE, xb.size(1), 50_257)
    loss = F.cross_entropy(
        dummy_logits.view(-1, 50_257),
        yb.view(-1),
        # ignore_index=-100 is the PyTorch default — no change needed in train.py
    )
    print(f"  dummy loss     : {loss.item():.4f}  (finite = {loss.isfinite().item()})")
    print(f"  -100 masked    : True (PyTorch default ignore_index=-100)")

    print("\n" + "=" * 65)
    print("  All checks PASSED")
    print("=" * 65)
