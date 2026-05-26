"""
dataset.py
==========
Data loading pipeline for JarvisLM.

Components:
    - Tokenizer          : Thin wrapper around tiktoken for encode / decode.
    - JarvisDataset      : torch.utils.data.Dataset that slices a token corpus
                           into overlapping (x, y) training pairs.
    - create_dataloader  : Factory that wires JarvisDataset into a DataLoader.

Training pair construction (next-token prediction):

    tokens : [t0, t1, t2, t3, t4, t5, ...]
                │                │
                ▼                ▼
    x[i]  : [t0, t1, t2, t3]    (input  — tokens i   to i+seq_len-1)
    y[i]  : [t1, t2, t3, t4]    (target — tokens i+1 to i+seq_len  )

    At every position p in the sequence, y[p] is the correct next token after
    x[p].  The model is trained to predict all positions simultaneously, which
    is what makes the Transformer's training so sample-efficient compared to
    RNN-style models that process one token at a time.

Memory layout:
    The entire corpus is encoded once and stored as a single contiguous
    torch.long tensor.  Individual samples are cheap views (no copies) into
    this buffer, making __getitem__ O(1) regardless of dataset size.

Reference:
    Karpathy, A. — "Let's build GPT from scratch"
    https://www.youtube.com/watch?v=kCc8FmEb1nY
"""

from typing import Optional

import torch
from torch.utils.data import Dataset, DataLoader
import tiktoken


# ──────────────────────────────────────────────────────────────────────────────
# 1. Tokenizer wrapper
# ──────────────────────────────────────────────────────────────────────────────

class Tokenizer:
    """
    Thin, stateless wrapper around a tiktoken BPE encoding.

    Using the GPT-2 encoding gives a 50,257-token vocabulary that is directly
    compatible with the default vocab_size used throughout this codebase.

    Args:
        encoding_name (str): Any tiktoken encoding name.
                             Defaults to "gpt2" (50,257 tokens, cl100k_base
                             is the alternative for GPT-4 style tokenisation).
    """

    def __init__(self, encoding_name: str = "gpt2") -> None:
        self._enc = tiktoken.get_encoding(encoding_name)

    # ── Properties ────────────────────────────────────────────────────────────

    @property
    def vocab_size(self) -> int:
        """Total number of tokens in the vocabulary."""
        return self._enc.n_vocab

    @property
    def eot_token(self) -> int:
        """End-of-text token ID (used to separate documents in the corpus)."""
        return self._enc.eot_token

    # ── Core API ──────────────────────────────────────────────────────────────

    def encode(self, text: str, add_eot: bool = False) -> list[int]:
        """
        Convert a string into a list of integer token IDs.

        Args:
            text    (str):  Raw text to tokenise.
            add_eot (bool): If True, append the end-of-text token. Useful when
                            concatenating multiple documents into one corpus so
                            the model learns where documents end.

        Returns:
            list[int]: Token ID sequence.
        """
        token_ids: list[int] = self._enc.encode(text, allowed_special={"<|endoftext|>"})
        if add_eot:
            token_ids.append(self.eot_token)
        return token_ids

    def decode(self, token_ids: list[int]) -> str:
        """
        Convert a list of integer token IDs back into a human-readable string.

        Args:
            token_ids (list[int]): Sequence of token IDs.

        Returns:
            str: Decoded text. May contain replacement characters if the token
                 stream is not a valid UTF-8 boundary-aligned sequence.
        """
        return self._enc.decode(token_ids)

    def encode_to_tensor(self, text: str, add_eot: bool = False) -> torch.Tensor:
        """
        Encode text and return a 1-D torch.long tensor.

        torch.long (int64) is the dtype required by nn.Embedding. Storing IDs
        as int32 would halve memory use (~3.5 % saving for a 100M-token corpus)
        but PyTorch embedding layers require int64, so we use long throughout.

        Args:
            text    (str):  Raw text.
            add_eot (bool): Append end-of-text token.

        Returns:
            torch.Tensor: Shape [len(tokens)], dtype=torch.long.
        """
        return torch.tensor(self.encode(text, add_eot), dtype=torch.long)


# ──────────────────────────────────────────────────────────────────────────────
# 2. Dataset
# ──────────────────────────────────────────────────────────────────────────────

class JarvisDataset(Dataset):
    """
    Character-level next-token prediction dataset for JarvisLM.

    The corpus is encoded once on construction and held in a single contiguous
    torch.long tensor (`self.tokens`).  Each sample is a fixed-length window
    of tokens — __getitem__ returns two views into that buffer (no copies):

        x = tokens[i   : i + max_seq_len]     ← model input
        y = tokens[i+1 : i + max_seq_len + 1] ← next-token targets

    The number of valid windows is  len(tokens) - max_seq_len,  which is why
    the corpus must have at least max_seq_len + 1 tokens.

    Args:
        text        (str):       Raw training text (any length).
        tokenizer   (Tokenizer): Tokenizer instance used to encode the text.
        max_seq_len (int):       Context window length (== model's max_seq_len).
        add_eot     (bool):      Whether to append the end-of-text token.
                                 Useful when the text is a single document.
    """

    def __init__(
        self,
        text:        str,
        tokenizer:   Tokenizer,
        max_seq_len: int,
        add_eot:     bool = True,
    ) -> None:
        super().__init__()

        self.max_seq_len: int = max_seq_len

        # ── Encode the entire corpus once ─────────────────────────────────────
        # Stored as a contiguous int64 tensor in CPU memory.
        # For multi-GB corpora this is kept on CPU and moved to the training
        # device per-batch by the DataLoader's collate / pin_memory path.
        self.tokens: torch.Tensor = tokenizer.encode_to_tensor(text, add_eot=add_eot)

        # ── Validate corpus size ──────────────────────────────────────────────
        min_tokens_needed: int = max_seq_len + 1
        if len(self.tokens) < min_tokens_needed:
            raise ValueError(
                f"Corpus is too short: got {len(self.tokens)} tokens but need "
                f"at least max_seq_len + 1 = {min_tokens_needed}. "
                f"Provide more text or reduce max_seq_len."
            )

    def __len__(self) -> int:
        """
        Number of valid (x, y) pairs in the dataset.

        Each window starts at index i and requires tokens[i+max_seq_len] to
        exist, so the last valid start is len(tokens) - max_seq_len - 1.
        """
        return len(self.tokens) - self.max_seq_len

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Retrieve the (input, target) pair for training sample `idx`.

        Both tensors are views into `self.tokens` — no memory is allocated.
        The DataLoader's default collate_fn will stack them into batches.

        Args:
            idx (int): Sample index in [0, len(self)).

        Returns:
            x (torch.Tensor): Input tokens,  shape [max_seq_len], dtype long.
            y (torch.Tensor): Target tokens, shape [max_seq_len], dtype long.
        """
        # Slice a window and its one-position-shifted target
        x: torch.Tensor = self.tokens[idx       : idx + self.max_seq_len]
        y: torch.Tensor = self.tokens[idx + 1   : idx + self.max_seq_len + 1]
        return x, y


# ──────────────────────────────────────────────────────────────────────────────
# 3. Multi-document corpus helper
# ──────────────────────────────────────────────────────────────────────────────

class JarvisCorpusDataset(Dataset):
    """
    Variant of JarvisDataset for training on multiple documents / files.

    Each document is encoded with an appended EOT token, then all documents
    are concatenated into a single flat token buffer — identical in structure
    to how GPT-2 and GPT-3 were trained on CommonCrawl / Books corpora.

    Args:
        documents   (list[str]): List of raw text strings (one per document).
        tokenizer   (Tokenizer): Shared Tokenizer instance.
        max_seq_len (int):       Context window length.
    """

    def __init__(
        self,
        documents:   list[str],
        tokenizer:   Tokenizer,
        max_seq_len: int,
    ) -> None:
        super().__init__()

        self.max_seq_len = max_seq_len

        # Encode all documents and concatenate with EOT separators
        all_tokens: list[torch.Tensor] = [
            tokenizer.encode_to_tensor(doc, add_eot=True)
            for doc in documents
        ]
        self.tokens = torch.cat(all_tokens)

        if len(self.tokens) < max_seq_len + 1:
            raise ValueError(
                f"Combined corpus ({len(self.tokens)} tokens) is too short "
                f"for max_seq_len={max_seq_len}."
            )

    def __len__(self) -> int:
        return len(self.tokens) - self.max_seq_len

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.tokens[idx     : idx + self.max_seq_len]
        y = self.tokens[idx + 1 : idx + self.max_seq_len + 1]
        return x, y


# ──────────────────────────────────────────────────────────────────────────────
# 4. DataLoader factory
# ──────────────────────────────────────────────────────────────────────────────

def create_dataloader(
    text:        str,
    tokenizer:   Tokenizer,
    max_seq_len: int,
    batch_size:  int,
    shuffle:     bool           = True,
    num_workers: int            = 0,
    pin_memory:  bool           = False,
    drop_last:   bool           = True,
    add_eot:     bool           = True,
) -> DataLoader:
    """
    Build a ready-to-use DataLoader from raw text.

    Args:
        text        (str):       Raw training text.
        tokenizer   (Tokenizer): Tokenizer instance.
        max_seq_len (int):       Context window length.
        batch_size  (int):       Number of (x, y) pairs per batch.
        shuffle     (bool):      Shuffle samples each epoch (True for training,
                                 False for validation / evaluation).
        num_workers (int):       Parallel data loading workers.
                                 0 = load in the main process (safe on Windows,
                                 which doesn't support fork-based multiprocessing
                                 with PyTorch DataLoader workers by default).
        pin_memory  (bool):      Pin host memory for faster CPU→GPU transfer.
                                 Set True when training on GPU.
        drop_last   (bool):      Drop the final incomplete batch (recommended
                                 for training to keep batch sizes uniform).
        add_eot     (bool):      Append end-of-text token to the corpus.

    Returns:
        DataLoader: Configured and ready to iterate.
    """
    dataset = JarvisDataset(
        text=text,
        tokenizer=tokenizer,
        max_seq_len=max_seq_len,
        add_eot=add_eot,
    )

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=drop_last,
    )


# ──────────────────────────────────────────────────────────────────────────────
# Smoke-test  (run: python dataset.py)
# ──────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import textwrap

    # ── Sample corpus ─────────────────────────────────────────────────────────
    # A tiny multi-paragraph text — enough to exercise all code paths.
    SAMPLE_TEXT = textwrap.dedent("""\
        The quick brown fox jumps over the lazy dog.
        In the beginning, there was light, and the light was good.
        To be, or not to be, that is the question — whether 'tis nobler in the
        mind to suffer the slings and arrows of outrageous fortune, or to take
        arms against a sea of troubles, and by opposing end them.
        It was the best of times, it was the worst of times, it was the age of
        wisdom, it was the age of foolishness, it was the epoch of belief, it
        was the epoch of incredulity, it was the season of Light, it was the
        season of Darkness, it was the spring of hope, it was the winter of
        despair — we had everything before us, we had nothing before us.
    """) * 20  # Repeat so we have enough tokens for a meaningful dataset

    MAX_SEQ_LEN = 32
    BATCH_SIZE  = 4

    # ── 1. Tokenizer ──────────────────────────────────────────────────────────
    tokenizer = Tokenizer("gpt2")
    raw_ids   = tokenizer.encode(SAMPLE_TEXT)

    print("=" * 65)
    print("  dataset.py smoke-test")
    print("=" * 65)
    print(f"  Vocab size       : {tokenizer.vocab_size:,}")
    print(f"  EOT token ID     : {tokenizer.eot_token}")
    print(f"  Corpus length    : {len(raw_ids):,} tokens")

    # Round-trip test
    decoded = tokenizer.decode(raw_ids[:10])
    print(f"  First 10 tokens  : {raw_ids[:10]}")
    print(f"  Decoded back     : {repr(decoded)}")

    # ── 2. Dataset ────────────────────────────────────────────────────────────
    dataset = JarvisDataset(SAMPLE_TEXT, tokenizer, max_seq_len=MAX_SEQ_LEN)
    print("-" * 65)
    print(f"  Dataset samples  : {len(dataset):,}")
    print(f"  Expected samples : {len(tokenizer.encode(SAMPLE_TEXT, add_eot=True)) - MAX_SEQ_LEN:,}")

    x0, y0 = dataset[0]
    print(f"  x[0] shape       : {list(x0.shape)}  dtype={x0.dtype}")
    print(f"  y[0] shape       : {list(y0.shape)}  dtype={y0.dtype}")

    # Verify the x/y offset — y should be x shifted by one position
    assert torch.equal(x0[1:], y0[:-1]), "x/y alignment FAILED — offset is wrong!"
    print(f"  x/y offset OK    : True  (y == x shifted by 1)")

    # ── 3. DataLoader ─────────────────────────────────────────────────────────
    loader = create_dataloader(
        text        = SAMPLE_TEXT,
        tokenizer   = tokenizer,
        max_seq_len = MAX_SEQ_LEN,
        batch_size  = BATCH_SIZE,
        shuffle     = True,
        num_workers = 0,    # 0 = main process (safe on Windows)
        drop_last   = True,
    )

    print("-" * 65)
    print(f"  Batches per epoch: {len(loader):,}")

    xb, yb = next(iter(loader))
    print(f"  Batch x shape    : {list(xb.shape)}  (expected [{BATCH_SIZE}, {MAX_SEQ_LEN}])")
    print(f"  Batch y shape    : {list(yb.shape)}  (expected [{BATCH_SIZE}, {MAX_SEQ_LEN}])")
    print(f"  Batch dtype      : {xb.dtype}  (must be torch.long for nn.Embedding)")
    print(f"  Token IDs in-range: {(xb >= 0).all().item() and (xb < tokenizer.vocab_size).all().item()}")

    # ── 4. Multi-document corpus ───────────────────────────────────────────────
    docs = [
        "The first document. It talks about the beginning of things.",
        "A second document with different content about language models.",
        "Document three covers training data and tokenization strategies.",
    ] * 30  # Repeat to get enough tokens

    corpus_ds = JarvisCorpusDataset(docs, tokenizer, max_seq_len=MAX_SEQ_LEN)
    print("-" * 65)
    print(f"  Corpus dataset   : {len(corpus_ds):,} samples from {len(docs)} documents")

    xc, yc = corpus_ds[0]
    assert xc.shape == torch.Size([MAX_SEQ_LEN]), "Corpus dataset shape error!"
    print(f"  Corpus x[0]      : {list(xc.shape)}  OK")

    print("=" * 65)
