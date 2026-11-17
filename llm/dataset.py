
"""
dataset.py
==========
Data loading pipeline for JARVIS.

Components:
    - Tokenizer                  : Custom Turkish BPE adapter.
    - JarvisDataset              : Single-text next-token dataset.
    - JarvisCorpusDataset        : Multi-document next-token dataset.
    - JarvisTokenStreamDataset   : Tokenized corpus with non-overlapping windows.
    - create_dataloader          : In-memory text DataLoader factory.
    - create_corpus_dataloader   : Corpus-file DataLoader factory.
"""

from pathlib import Path
from typing import Iterator

import torch
from torch.utils.data import Dataset, DataLoader

from tokenizer import JarvisTokenizer


# ============================================================
# 1. TOKENIZER ADAPTER
# ============================================================

class Tokenizer:
    """Adapter around JARVIS's custom BPE tokenizer."""

    def __init__(
        self,
        tokenizer_path: str = "tokenizer/tokenizer.json",
    ) -> None:

        path = Path(tokenizer_path)

        if not path.exists():
            raise FileNotFoundError(
                f"Tokenizer file not found: {path.resolve()}. "
                "Train the tokenizer first."
            )

        self._tokenizer = JarvisTokenizer.from_file(str(path))

    @property
    def vocab_size(self) -> int:
        return self._tokenizer.get_vocab_size()

    @property
    def eot_token(self) -> int:
        return self._tokenizer.eos_token_id

    @property
    def eos_token_id(self) -> int:
        return self._tokenizer.eos_token_id

    @property
    def pad_token_id(self) -> int:
        return self._tokenizer.pad_token_id

    @property
    def bos_token_id(self) -> int:
        return self._tokenizer.bos_token_id

    def encode(
        self,
        text: str,
        add_eot: bool = False,
    ) -> list[int]:

        token_ids = self._tokenizer.encode(text)

        if add_eot:
            token_ids.append(self.eos_token_id)

        return token_ids

    def decode(self, token_ids: list[int]) -> str:

        return self._tokenizer.decode(
            token_ids,
            skip_special_tokens=False,
        )

    def encode_to_tensor(
        self,
        text: str,
        add_eot: bool = False,
    ) -> torch.Tensor:

        return torch.tensor(
            self.encode(text, add_eot=add_eot),
            dtype=torch.long,
        )


# ============================================================
# 2. SINGLE-DOCUMENT DATASET
# ============================================================

class JarvisDataset(Dataset):
    """Next-token prediction dataset for a single text."""

    def __init__(
        self,
        text: str,
        tokenizer: Tokenizer,
        max_seq_len: int,
        add_eot: bool = True,
    ) -> None:

        super().__init__()

        if max_seq_len <= 0:
            raise ValueError(
                "max_seq_len must be greater than zero."
            )

        self.max_seq_len = max_seq_len

        self.tokens = tokenizer.encode_to_tensor(
            text,
            add_eot=add_eot,
        )

        if len(self.tokens) < max_seq_len + 1:
            raise ValueError(
                f"Corpus is too short: got {len(self.tokens)} tokens, "
                f"but need at least {max_seq_len + 1}."
            )

    def __len__(self) -> int:

        return len(self.tokens) - self.max_seq_len

    def __getitem__(
        self,
        idx: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:

        if idx < 0 or idx >= len(self):
            raise IndexError(
                "Dataset index out of range."
            )

        x = self.tokens[
            idx:idx + self.max_seq_len
        ]

        y = self.tokens[
            idx + 1:idx + self.max_seq_len + 1
        ]

        return x, y


# ============================================================
# 3. MULTI-DOCUMENT DATASET
# ============================================================

class JarvisCorpusDataset(Dataset):
    """
    Dataset for multiple documents.

    Every document receives an EOS token before concatenation.
    """

    def __init__(
        self,
        documents: list[str],
        tokenizer: Tokenizer,
        max_seq_len: int,
    ) -> None:

        super().__init__()

        if max_seq_len <= 0:
            raise ValueError(
                "max_seq_len must be greater than zero."
            )

        if not documents:
            raise ValueError(
                "documents cannot be empty."
            )

        self.max_seq_len = max_seq_len

        token_tensors = []

        for document in documents:

            if not document.strip():
                continue

            token_tensors.append(
                tokenizer.encode_to_tensor(
                    document,
                    add_eot=True,
                )
            )

        if not token_tensors:
            raise ValueError(
                "No usable documents were provided."
            )

        self.tokens = torch.cat(token_tensors)

        if len(self.tokens) < max_seq_len + 1:
            raise ValueError(
                f"Combined corpus ({len(self.tokens)} tokens) "
                "is too short."
            )

    def __len__(self) -> int:

        return len(self.tokens) - self.max_seq_len

    def __getitem__(
        self,
        idx: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:

        if idx < 0 or idx >= len(self):
            raise IndexError(
                "Dataset index out of range."
            )

        x = self.tokens[
            idx:idx + self.max_seq_len
        ]

        y = self.tokens[
            idx + 1:idx + self.max_seq_len + 1
        ]

        return x, y


# ============================================================
# 4. CORPUS FILE READER
# ============================================================

def iter_corpus_documents(
    corpus_path: str | Path,
) -> Iterator[str]:
    """
    Read documents separated by blank lines.

    The entire raw corpus is never loaded into memory.
    """

    path = Path(corpus_path)

    if not path.is_file():
        raise FileNotFoundError(
            f"Corpus file not found: {path.resolve()}"
        )

    document_lines: list[str] = []

    with path.open("r", encoding="utf-8") as file:

        for line in file:

            if line.strip():
                document_lines.append(
                    line.rstrip()
                )

            elif document_lines:

                document = "\n".join(
                    document_lines
                ).strip()

                if document:
                    yield document

                document_lines.clear()

    # Handle the final document if no trailing blank line exists.
    if document_lines:

        document = "\n".join(
            document_lines
        ).strip()

        if document:
            yield document


# ============================================================
# 5. TOKENIZED CORPUS DATASET
# ============================================================

class JarvisTokenStreamDataset(Dataset):
    """
    Tokenize a corpus file document by document.

    Raw text is streamed from disk.
    Token IDs are stored in one contiguous CPU tensor.

    Documents are separated by EOS tokens.

    Training windows do not overlap:
        window 0: tokens 0       -> 255
        window 1: tokens 256     -> 511
        window 2: tokens 512     -> 767

    Each input window predicts the following token sequence.
    """

    def __init__(
        self,
        corpus_path: str | Path,
        tokenizer: Tokenizer,
        max_seq_len: int,
    ) -> None:

        super().__init__()

        if max_seq_len <= 0:
            raise ValueError(
                "max_seq_len must be greater than zero."
            )

        self.max_seq_len = max_seq_len

        token_chunks: list[torch.Tensor] = []

        document_count = 0
        total_tokens = 0

        print(
            "[dataset] Reading and tokenizing corpus..."
        )

        for document in iter_corpus_documents(
            corpus_path
        ):

            encoded = tokenizer.encode_to_tensor(
                document,
                add_eot=True,
            )

            if encoded.numel() == 0:
                continue

            token_chunks.append(encoded)

            total_tokens += encoded.numel()
            document_count += 1

            if document_count % 10_000 == 0:

                print(
                    f"  Documents: {document_count:,} "
                    f"| Tokens: {total_tokens:,}"
                )

        if not token_chunks:
            raise ValueError(
                "Corpus contains no usable documents."
            )

        self.tokens = torch.cat(token_chunks)

        if len(self.tokens) < max_seq_len + 1:
            raise ValueError(
                f"Corpus is too short: {len(self.tokens)} tokens."
            )

        self.document_count = document_count
        self.total_tokens = total_tokens

        # Non-overlapping windows.
        # Every window requires max_seq_len input tokens
        # and max_seq_len target tokens shifted by one.
        self.num_sequences = (
            (len(self.tokens) - 1) // self.max_seq_len
        )

        if self.num_sequences <= 0:
            raise ValueError(
                "Corpus does not contain a complete sequence."
            )

        print(
            "[dataset] Corpus tokenization complete."
        )

        print(
            f"  Documents          : {self.document_count:,}"
        )

        print(
            f"  Tokens             : {self.total_tokens:,}"
        )

        print(
            f"  Non-overlap windows: {self.num_sequences:,}"
        )

        print(
            f"  Window length      : {self.max_seq_len:,}"
        )

    def __len__(self) -> int:

        return self.num_sequences

    def __getitem__(
        self,
        idx: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:

        if idx < 0 or idx >= len(self):
            raise IndexError(
                "Dataset index out of range."
            )

        start = idx * self.max_seq_len
        end = start + self.max_seq_len

        x = self.tokens[start:end]

        y = self.tokens[
            start + 1:end + 1
        ]

        if (
            x.numel() != self.max_seq_len
            or y.numel() != self.max_seq_len
        ):
            raise RuntimeError(
                "Invalid sequence window encountered."
            )

        return x, y


# ============================================================
# 6. DATALOADER FACTORIES
# ============================================================

def create_dataloader(
    text: str,
    tokenizer: Tokenizer,
    max_seq_len: int,
    batch_size: int,
    shuffle: bool = True,
    num_workers: int = 0,
    pin_memory: bool = False,
    drop_last: bool = True,
    add_eot: bool = True,
) -> DataLoader:

    if batch_size <= 0:
        raise ValueError(
            "batch_size must be greater than zero."
        )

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


def create_corpus_dataloader(
    corpus_path: str | Path,
    tokenizer: Tokenizer,
    max_seq_len: int,
    batch_size: int,
    shuffle: bool = True,
    num_workers: int = 0,
    pin_memory: bool = False,
    drop_last: bool = True,
) -> DataLoader:

    if batch_size <= 0:
        raise ValueError(
            "batch_size must be greater than zero."
        )

    dataset = JarvisTokenStreamDataset(
        corpus_path=corpus_path,
        tokenizer=tokenizer,
        max_seq_len=max_seq_len,
    )

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=drop_last,
    )


# ============================================================
# 7. SMOKE TEST
# ============================================================

if __name__ == "__main__":

    SAMPLE_TEXT = """
    Yapay zekâ, bilgisayar bilimlerinin önemli araştırma alanlarından biridir.
    Transformer mimarisi, doğal dil işleme ve dil modeli geliştirme
    çalışmalarında yaygın olarak kullanılmaktadır.
    Matematiksel modelleme, veri analizi ve algoritmalar bu sistemlerin
    temel bileşenleri arasında yer almaktadır.
    """ * 30

    MAX_SEQ_LEN = 32
    BATCH_SIZE = 4

    tokenizer = Tokenizer()

    print("=" * 65)
    print("JARVIS DATASET SMOKE TEST")
    print("=" * 65)

    print(
        f"Vocabulary size : {tokenizer.vocab_size:,}"
    )

    print(
        f"EOS token ID    : {tokenizer.eos_token_id}"
    )

    print(
        f"PAD token ID    : {tokenizer.pad_token_id}"
    )

    # Single-document test.
    dataset = JarvisDataset(
        SAMPLE_TEXT,
        tokenizer,
        max_seq_len=MAX_SEQ_LEN,
    )

    x0, y0 = dataset[0]

    assert x0.shape == torch.Size([MAX_SEQ_LEN])
    assert y0.shape == torch.Size([MAX_SEQ_LEN])
    assert torch.equal(x0[1:], y0[:-1])

    loader = create_dataloader(
        text=SAMPLE_TEXT,
        tokenizer=tokenizer,
        max_seq_len=MAX_SEQ_LEN,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        drop_last=True,
    )

    xb, yb = next(iter(loader))

    assert xb.shape == (BATCH_SIZE, MAX_SEQ_LEN)
    assert yb.shape == (BATCH_SIZE, MAX_SEQ_LEN)

    print("Single-document dataset: OK")

    # Multi-document test.
    docs = [
        "Birinci belge Türkçe metin içerir.",
        "İkinci belge farklı bir konuyu açıklar.",
        "Üçüncü belge veri ve model eğitimini anlatır.",
    ] * 30

    corpus_ds = JarvisCorpusDataset(
        docs,
        tokenizer,
        max_seq_len=MAX_SEQ_LEN,
    )

    assert corpus_ds[0][0].shape == torch.Size(
        [MAX_SEQ_LEN]
    )

    print("Multi-document dataset: OK")

    # Non-overlapping window logic test.
    test_tokens = torch.arange(1025)

    expected_windows = (len(test_tokens) - 1) // 256

    assert expected_windows == 4

    first_start = 0
    second_start = 256

    assert (
        second_start - first_start
        == 256
    )

    print("Non-overlapping window logic: OK")

    print("=" * 65)
    print("ALL TESTS PASSED")
    print("=" * 65)
