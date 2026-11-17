
"""
chat_dataset.py
===============

Instruction-tuning dataset pipeline for JarvisLM.

Features:
    - Custom Turkish BPE tokenization
    - User and assistant delimiters
    - Assistant-only loss masking
    - Left-side prompt truncation
    - Response preservation
    - Dynamic right-padding
    - Invalid JSON validation
    - Configurable DataLoader
    - CUDA pin_memory support
"""

import json
from pathlib import Path
from functools import partial
from typing import Optional

import torch
from torch.utils.data import Dataset, DataLoader

from tokenizer import JarvisTokenizer


# ============================================================
# CHAT TOKENS
# ============================================================

USER_TOKEN = "<|user|>"
ASSISTANT_TOKEN = "<|assistant|>"
EOT_TOKEN = "<|endoftext|>"

DEFAULT_TOKENIZER_PATH = "tokenizer/tokenizer.json"


# ============================================================
# CHAT FORMATTING
# ============================================================

def format_chat(
    instruction: str,
    input_ctx: Optional[str],
    output: str
) -> tuple[str, str]:
    """Formats one instruction-response conversation."""

    if not isinstance(instruction, str):
        raise TypeError("instruction must be a string.")

    if not isinstance(output, str):
        raise TypeError("output must be a string.")

    if input_ctx is not None and not isinstance(input_ctx, str):
        raise TypeError("input_ctx must be a string or None.")

    instruction = instruction.strip()
    output = output.strip()
    input_ctx = (input_ctx or "").strip()

    if not instruction:
        raise ValueError("instruction cannot be empty.")

    if not output:
        raise ValueError("output cannot be empty.")

    prompt = f"{USER_TOKEN}\n{instruction}\n"

    if input_ctx:
        prompt += f"{input_ctx}\n"

    prompt += f"{ASSISTANT_TOKEN}\n"

    response = f"{output}{EOT_TOKEN}"

    return prompt, response


# ============================================================
# CHAT DATASET
# ============================================================

class ChatDataset(Dataset):
    """
    Dataset for instruction tuning.

    x:
        Input token IDs.

    y:
        Target token IDs.

    Prompt targets are masked with -100 so that only
    assistant response tokens contribute to the loss.
    """

    def __init__(
        self,
        jsonl_path: str | Path,
        max_seq_len: int,
        tokenizer_path: str | Path = DEFAULT_TOKENIZER_PATH,
        pad_token_id: Optional[int] = None
    ):
        if not isinstance(max_seq_len, int) or max_seq_len < 2:
            raise ValueError("max_seq_len must be an integer >= 2.")

        self.jsonl_path = Path(jsonl_path)
        self.max_seq_len = max_seq_len

        tokenizer_file = Path(tokenizer_path)

        if not tokenizer_file.is_file():
            raise FileNotFoundError(
                f"Tokenizer file not found: {tokenizer_file}"
            )

        self.tokenizer = JarvisTokenizer.from_file(
            str(tokenizer_file)
        )

        self.vocab_size = self.tokenizer.get_vocab_size()
        self.eos_token_id = self.tokenizer.eos_token_id

        if pad_token_id is None:
            pad_token_id = self.tokenizer.pad_token_id

        if not isinstance(pad_token_id, int) or pad_token_id < 0:
            raise ValueError("pad_token_id must be a non-negative integer.")

        if pad_token_id >= self.vocab_size:
            raise ValueError("pad_token_id is outside the vocabulary.")

        self.pad_token_id = pad_token_id

        self.samples: list[tuple[list[int], list[int]]] = []

        self._load()

    # --------------------------------------------------------
    # TOKENIZATION
    # --------------------------------------------------------

    def _encode(self, text: str) -> list[int]:
        return self.tokenizer.encode(text)

    # --------------------------------------------------------
    # SAMPLE PREPARATION
    # --------------------------------------------------------

    def _prepare_sample(
        self,
        prompt_ids: list[int],
        response_ids: list[int]
    ) -> Optional[tuple[list[int], list[int]]]:
        """
        Creates a training sample.

        The input length is limited to max_seq_len.
        The combined sequence may contain max_seq_len + 1
        tokens because targets are shifted by one position.

        Prompt truncation happens from the left.
        Response tokens are preserved preferentially.
        """

        if not prompt_ids or not response_ids:
            return None

        # Preserve EOS even when the response is too long.
        if len(response_ids) > self.max_seq_len:
            response_ids = (
                response_ids[:self.max_seq_len - 1]
                + [self.eos_token_id]
            )

        prompt_budget = (
            self.max_seq_len + 1 - len(response_ids)
        )

        if prompt_budget < 1:
            return None

        # Keep the end of the prompt nearest to assistant.
        if len(prompt_ids) > prompt_budget:
            prompt_ids = prompt_ids[-prompt_budget:]

        full_ids = prompt_ids + response_ids

        if len(full_ids) < 2:
            return None

        x = full_ids[:-1]
        y = full_ids[1:]

        prompt_len = len(prompt_ids)

        # The first response token is predicted from the
        # final prompt token, so mask only earlier targets.
        mask_length = prompt_len - 1

        if mask_length > 0:
            y[:mask_length] = [-100] * mask_length

        if not any(token != -100 for token in y):
            return None

        return x, y

    # --------------------------------------------------------
    # DATA LOADING
    # --------------------------------------------------------

    def _load(self) -> None:
        """Reads JSONL records and prepares training samples."""

        if not self.jsonl_path.is_file():
            raise FileNotFoundError(
                f"Dataset file not found: {self.jsonl_path}"
            )

        total_lines = 0
        skipped_lines = 0
        truncated_samples = 0

        with self.jsonl_path.open(
            "r",
            encoding="utf-8"
        ) as file:

            for line_number, line in enumerate(file, start=1):

                line = line.strip()

                if not line:
                    continue

                total_lines += 1

                try:
                    record = json.loads(line)

                except json.JSONDecodeError:
                    skipped_lines += 1
                    print(
                        f"[Warning] Invalid JSON at line {line_number}."
                    )
                    continue

                if not isinstance(record, dict):
                    skipped_lines += 1
                    continue

                instruction = record.get("instruction", "")
                input_ctx = record.get("input", "")
                output = record.get("output", "")

                if not isinstance(instruction, str):
                    skipped_lines += 1
                    continue

                if not isinstance(input_ctx, str):
                    skipped_lines += 1
                    continue

                if not isinstance(output, str):
                    skipped_lines += 1
                    continue

                if not instruction.strip() or not output.strip():
                    skipped_lines += 1
                    continue

                try:
                    prompt, response = format_chat(
                        instruction=instruction,
                        input_ctx=input_ctx,
                        output=output
                    )

                except (TypeError, ValueError):
                    skipped_lines += 1
                    continue

                prompt_ids = self._encode(prompt)
                response_ids = self._encode(response)

                original_length = (
                    len(prompt_ids) + len(response_ids)
                )

                sample = self._prepare_sample(
                    prompt_ids,
                    response_ids
                )

                if sample is None:
                    skipped_lines += 1
                    continue

                self.samples.append(sample)

                if original_length > self.max_seq_len + 1:
                    truncated_samples += 1

        print("\nChatDataset loading complete")
        print("-----------------------------")
        print(f"Dataset file    : {self.jsonl_path}")
        print(f"Total records   : {total_lines}")
        print(f"Loaded samples  : {len(self.samples)}")
        print(f"Skipped records : {skipped_lines}")
        print(f"Truncated       : {truncated_samples}")
        print(f"Max seq length  : {self.max_seq_len}")
        print(f"Vocabulary size : {self.vocab_size}")
        print(f"EOS token ID    : {self.eos_token_id}")
        print(f"PAD token ID    : {self.pad_token_id}")

    # --------------------------------------------------------
    # DATASET INTERFACE
    # --------------------------------------------------------

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(
        self,
        index: int
    ) -> tuple[torch.Tensor, torch.Tensor]:

        x, y = self.samples[index]

        return (
            torch.tensor(x, dtype=torch.long),
            torch.tensor(y, dtype=torch.long)
        )


# ============================================================
# COLLATE FUNCTION
# ============================================================

def chat_collate_fn(
    batch: list[tuple[torch.Tensor, torch.Tensor]],
    pad_token_id: int = 0
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Dynamically pads samples to the longest sequence.

    Input padding:
        pad_token_id

    Target padding:
        -100
    """

    if not batch:
        raise ValueError("Cannot collate an empty batch.")

    if not isinstance(pad_token_id, int) or pad_token_id < 0:
        raise ValueError("pad_token_id must be non-negative.")

    max_len = 0

    for sample in batch:

        if not isinstance(sample, (tuple, list)) or len(sample) != 2:
            raise ValueError("Each sample must contain (x, y).")

        x, y = sample

        if x.ndim != 1 or y.ndim != 1:
            raise ValueError("x and y must be 1D tensors.")

        if x.shape != y.shape:
            raise ValueError("Input and target lengths must match.")

        if x.numel() == 0:
            raise ValueError("Empty sequences are not supported.")

        max_len = max(max_len, x.size(0))

    batch_size = len(batch)

    x_batch = torch.full(
        (batch_size, max_len),
        fill_value=pad_token_id,
        dtype=torch.long
    )

    y_batch = torch.full(
        (batch_size, max_len),
        fill_value=-100,
        dtype=torch.long
    )

    for index, (x, y) in enumerate(batch):

        seq_len = x.size(0)

        x_batch[index, :seq_len] = x
        y_batch[index, :seq_len] = y

    return x_batch, y_batch


# ============================================================
# DATALOADER FACTORY
# ============================================================

def create_chat_dataloader(
    jsonl_path: str | Path,
    max_seq_len: int,
    batch_size: int = 4,
    shuffle: bool = True,
    num_workers: int = 0,
    pad_token_id: Optional[int] = None,
    pin_memory: bool = False,
    drop_last: bool = False,
    tokenizer_path: str | Path = DEFAULT_TOKENIZER_PATH
) -> DataLoader:
    """
    Creates a DataLoader for chat fine-tuning.

    pin_memory:
        Enables pinned host memory, useful when transferring
        batches to CUDA devices.
    """

    if not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError("batch_size must be an integer >= 1.")

    if not isinstance(num_workers, int) or num_workers < 0:
        raise ValueError("num_workers must be a non-negative integer.")

    if not isinstance(pin_memory, bool):
        raise TypeError("pin_memory must be a boolean.")

    dataset = ChatDataset(
        jsonl_path=jsonl_path,
        max_seq_len=max_seq_len,
        tokenizer_path=tokenizer_path,
        pad_token_id=pad_token_id
    )

    if len(dataset) == 0:
        raise ValueError(
            "ChatDataset contains no valid training samples."
        )

    collate_fn = partial(
        chat_collate_fn,
        pad_token_id=dataset.pad_token_id
    )

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=collate_fn,
        pin_memory=pin_memory,
        drop_last=drop_last
    )


# ============================================================
# SMOKE TEST
# ============================================================

if __name__ == "__main__":

    print("JARVIS ChatDataset Smoke Test")
    print("=============================")

    JSONL_PATH = (
        Path(__file__).resolve().parent
        / "data"
        / "jarvis_turkish.jsonl"
    )

    MAX_SEQ_LEN = 256
    BATCH_SIZE = 4

    # Test 1: Chat formatting
    prompt, response = format_chat(
        instruction="What is Python?",
        input_ctx="Explain briefly.",
        output="Python is a programming language."
    )

    print("\n[Test 1] Chat formatting")
    print("Prompt contains user token:", USER_TOKEN in prompt)
    print("Prompt contains assistant token:", ASSISTANT_TOKEN in prompt)
    print("Response contains EOT:", response.endswith(EOT_TOKEN))

    # Test 2: Dataset loading
    print("\n[Test 2] Dataset loading")

    dataset = ChatDataset(
        jsonl_path=JSONL_PATH,
        max_seq_len=MAX_SEQ_LEN
    )

    assert len(dataset) > 0

    print("Dataset samples:", len(dataset))

    # Test 3: Sample structure
    print("\n[Test 3] Sample structure")

    x, y = dataset[0]

    print("Input shape :", list(x.shape))
    print("Target shape:", list(y.shape))
    print("Input dtype :", x.dtype)
    print("Target dtype:", y.dtype)

    assert x.shape == y.shape
    assert x.dtype == torch.long
    assert y.dtype == torch.long
    assert x.numel() <= MAX_SEQ_LEN

    active_targets = (y != -100).sum().item()

    print("Active assistant targets:", active_targets)
    assert active_targets > 0

    # Test 4: Assistant-only masking
    print("\n[Test 4] Assistant-only masking")

    first_active = next(
        index
        for index, token in enumerate(y.tolist())
        if token != -100
    )

    print("First active target index:", first_active)

    print(
        "Prompt targets masked:",
        all(
            token == -100
            for token in y[:first_active].tolist()
        )
    )

    # Test 5: Collate function
    print("\n[Test 5] Collate function")

    batch = [
        dataset[0],
        dataset[min(1, len(dataset) - 1)]
    ]

    batch_x, batch_y = chat_collate_fn(
        batch,
        pad_token_id=dataset.pad_token_id
    )

    print("Batch input shape :", list(batch_x.shape))
    print("Batch target shape:", list(batch_y.shape))

    assert batch_x.shape == batch_y.shape
    assert batch_x.ndim == 2

    # Test 6: DataLoader without pinned memory
    print("\n[Test 6] DataLoader")

    dataloader = create_chat_dataloader(
        jsonl_path=JSONL_PATH,
        max_seq_len=MAX_SEQ_LEN,
        batch_size=BATCH_SIZE,
        shuffle=False,
        pin_memory=False
    )

    batch_x, batch_y = next(iter(dataloader))

    print("DataLoader batch x:", list(batch_x.shape))
    print("DataLoader batch y:", list(batch_y.shape))

    assert batch_x.shape == batch_y.shape
    assert batch_x.dtype == torch.long
    assert batch_y.dtype == torch.long

    # Test 7: DataLoader with pinned memory option
    print("\n[Test 7] pin_memory compatibility")

    pinned_loader = create_chat_dataloader(
        jsonl_path=JSONL_PATH,
        max_seq_len=MAX_SEQ_LEN,
        batch_size=BATCH_SIZE,
        shuffle=False,
        pin_memory=True
    )

    pinned_x, pinned_y = next(iter(pinned_loader))

    print("pin_memory accepted:", pinned_loader.pin_memory)
    print("Pinned loader batch shape:", list(pinned_x.shape))

    assert pinned_loader.pin_memory is True
    assert pinned_x.shape == pinned_y.shape

    # Test 8: CrossEntropyLoss compatibility
    print("\n[Test 8] CrossEntropyLoss compatibility")

    vocab_size = dataset.vocab_size

    dummy_logits = torch.randn(
        batch_x.size(0),
        batch_x.size(1),
        vocab_size
    )

    loss = torch.nn.functional.cross_entropy(
        dummy_logits.reshape(-1, vocab_size),
        batch_y.reshape(-1),
        ignore_index=-100
    )

    print("Dummy loss:", round(loss.item(), 4))

    assert torch.isfinite(loss)

    # Final result
    print("\n=============================")
    print("All ChatDataset tests passed!")
    print("=============================")
