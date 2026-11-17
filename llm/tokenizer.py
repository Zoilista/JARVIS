
"""
tokenizer.py
============
Turkish BPE tokenizer for JarvisLM.

Features:
    - 16K BPE vocabulary
    - UTF-8 Turkish text support
    - Special tokens for chat formatting
    - Train and save tokenizer
    - Load tokenizer from disk
    - Encode / decode
    - PyTorch tensor conversion
    - Input and tokenizer validation
    - Built-in smoke tests
"""

from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Iterable, Optional

import torch
from tokenizers import Tokenizer as HFTokenizer
from tokenizers import decoders, models, pre_tokenizers, trainers


# ---------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------

VOCAB_SIZE = 16_000

SPECIAL_TOKENS = [
    "<|pad|>",
    "<|unk|>",
    "<|bos|>",
    "<|endoftext|>",
    "<|user|>",
    "<|assistant|>",
]


# ---------------------------------------------------------------------
# Tokenizer
# ---------------------------------------------------------------------

class JarvisTokenizer:
    """BPE tokenizer wrapper for JarvisLM."""

    def __init__(self, tokenizer: HFTokenizer):
        if not isinstance(tokenizer, HFTokenizer):
            raise TypeError("tokenizer must be a Hugging Face Tokenizer.")

        self._tokenizer = tokenizer

        self.pad_token_id = self._get_id("<|pad|>")
        self.unk_token_id = self._get_id("<|unk|>")
        self.bos_token_id = self._get_id("<|bos|>")
        self.eos_token_id = self._get_id("<|endoftext|>")
        self.user_token_id = self._get_id("<|user|>")
        self.assistant_token_id = self._get_id("<|assistant|>")

        self.eot_token = self.eos_token_id
        self.vocab_size = self._tokenizer.get_vocab_size()

        self._validate_special_tokens()

    def _get_id(self, token: str) -> int:
        token_id = self._tokenizer.token_to_id(token)

        if token_id is None:
            raise ValueError(
                f"Special token is missing from tokenizer: {token}"
            )

        return token_id

    def _validate_special_tokens(self) -> None:
        """Ensure all required special tokens have unique IDs."""

        token_ids = [
            self.pad_token_id,
            self.unk_token_id,
            self.bos_token_id,
            self.eos_token_id,
            self.user_token_id,
            self.assistant_token_id,
        ]

        if len(set(token_ids)) != len(token_ids):
            raise ValueError(
                "Special tokens must have unique token IDs."
            )

        if self.vocab_size <= max(token_ids):
            raise ValueError(
                "Special token ID exceeds tokenizer vocabulary size."
            )

    # -----------------------------------------------------------------
    # Training
    # -----------------------------------------------------------------

    @classmethod
    def train(
        cls,
        files: Iterable[str | Path] | str | Path,
        output_dir: str | Path = "tokenizer",
        vocab_size: int = VOCAB_SIZE,
    ) -> "JarvisTokenizer":
        """
        Train a BPE tokenizer from UTF-8 text files.

        Each file should contain natural Turkish text.
        One document or paragraph per line is recommended.
        """

        if isinstance(vocab_size, bool) or not isinstance(vocab_size, int):
            raise TypeError("vocab_size must be an integer.")

        if vocab_size <= len(SPECIAL_TOKENS):
            raise ValueError(
                "Vocabulary size must exceed the number of special tokens."
            )

        if isinstance(files, (str, Path)):
            files = [files]
        else:
            files = list(files)

        if not files:
            raise ValueError("At least one training file is required.")

        training_files = []

        for file in files:
            path = Path(file)

            if not path.is_file():
                raise FileNotFoundError(
                    f"Training corpus not found: {path}"
                )

            if path.stat().st_size == 0:
                raise ValueError(
                    f"Training corpus is empty: {path}"
                )

            training_files.append(str(path))

        tokenizer = HFTokenizer(
            models.BPE(unk_token="<|unk|>")
        )

        tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(
            add_prefix_space=False
        )

        tokenizer.decoder = decoders.ByteLevel()

        trainer = trainers.BpeTrainer(
            vocab_size=vocab_size,
            min_frequency=2,
            special_tokens=SPECIAL_TOKENS,
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
            show_progress=True,
        )

        tokenizer.train(
            files=training_files,
            trainer=trainer,
        )

        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        tokenizer_path = output_dir / "tokenizer.json"
        tokenizer.save(str(tokenizer_path))

        result = cls(tokenizer)

        print("[tokenizer] Training complete.")
        print(
            f"[tokenizer] Vocabulary size: "
            f"{result.get_vocab_size():,}"
        )
        print(f"[tokenizer] Saved to: {tokenizer_path}")

        return result

    # -----------------------------------------------------------------
    # Loading
    # -----------------------------------------------------------------

    @classmethod
    def from_file(
        cls,
        path: str | Path = "tokenizer/tokenizer.json",
    ) -> "JarvisTokenizer":
        """Load a previously trained tokenizer."""

        path = Path(path)

        if not path.is_file():
            raise FileNotFoundError(
                f"Tokenizer file not found: {path}"
            )

        if path.stat().st_size == 0:
            raise ValueError(
                f"Tokenizer file is empty: {path}"
            )

        tokenizer = HFTokenizer.from_file(str(path))

        return cls(tokenizer)

    # -----------------------------------------------------------------
    # Encoding / Decoding
    # -----------------------------------------------------------------

    def encode(
        self,
        text: str,
        add_special_tokens: bool = False,
    ) -> list[int]:
        """Convert text into token IDs."""

        if not isinstance(text, str):
            raise TypeError("text must be a string.")

        if not isinstance(add_special_tokens, bool):
            raise TypeError("add_special_tokens must be a boolean.")

        return self._tokenizer.encode(
            text,
            add_special_tokens=add_special_tokens,
        ).ids

    def decode(
        self,
        token_ids: list[int],
        skip_special_tokens: bool = True,
    ) -> str:
        """Convert token IDs back into text."""

        if not isinstance(token_ids, (list, tuple)):
            raise TypeError("token_ids must be a list or tuple.")

        if not isinstance(skip_special_tokens, bool):
            raise TypeError(
                "skip_special_tokens must be a boolean."
            )

        for token_id in token_ids:
            if isinstance(token_id, bool) or not isinstance(token_id, int):
                raise TypeError(
                    "Every token ID must be an integer."
                )

            if token_id < 0 or token_id >= self.vocab_size:
                raise ValueError(
                    f"Token ID out of range: {token_id}"
                )

        return self._tokenizer.decode(
            list(token_ids),
            skip_special_tokens=skip_special_tokens,
        )

    # -----------------------------------------------------------------
    # PyTorch
    # -----------------------------------------------------------------

    def encode_to_tensor(
        self,
        text: str,
        device: Optional[torch.device] = None,
    ) -> torch.Tensor:
        """Encode text and return a PyTorch tensor."""

        token_ids = self.encode(text)

        return torch.tensor(
            token_ids,
            dtype=torch.long,
            device=device,
        )

    # -----------------------------------------------------------------
    # Saving
    # -----------------------------------------------------------------

    def save(self, path: str | Path) -> None:
        """Save tokenizer to a JSON file."""

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        self._tokenizer.save(str(path))

    # -----------------------------------------------------------------
    # Vocabulary
    # -----------------------------------------------------------------

    def get_vocab_size(self) -> int:
        return self._tokenizer.get_vocab_size()


# ---------------------------------------------------------------------
# Smoke Tests
# ---------------------------------------------------------------------

def run_smoke_tests() -> None:
    print("=" * 60)
    print("JARVIS TOKENIZER SMOKE TEST")
    print("=" * 60)

    with TemporaryDirectory() as temp_dir:
        temp_path = Path(temp_dir)

        corpus_path = temp_path / "test_corpus.txt"

        corpus_path.write_text(
            (
                "Merhaba, bugün yapay zeka ve matematik çalışıyoruz.\n"
                "Türkiye'nin doğal güzellikleri oldukça fazladır.\n"
                "Bilgisayar bilimleri algoritmalar ve veri yapıları içerir.\n"
                "Transformer modelleri metin verileri üzerinde eğitilir.\n"
            ) * 100,
            encoding="utf-8",
        )

        tokenizer_dir = temp_path / "tokenizer"

        # 1. Training
        tokenizer = JarvisTokenizer.train(
            files=corpus_path,
            output_dir=tokenizer_dir,
            vocab_size=512,
        )

        assert tokenizer.get_vocab_size() > 0
        print("[1] Tokenizer training: OK")

        # 2. Special tokens
        assert tokenizer.pad_token_id == 0
        assert tokenizer.unk_token_id == 1
        assert tokenizer.bos_token_id == 2
        assert tokenizer.eos_token_id == 3
        assert tokenizer.user_token_id == 4
        assert tokenizer.assistant_token_id == 5

        print("[2] Special token IDs: OK")

        # 3. Turkish text encoding
        text = "Merhaba, Türkiye! Şğüİıçö ÖĞÜ"

        token_ids = tokenizer.encode(text)

        assert isinstance(token_ids, list)
        assert len(token_ids) > 0
        assert all(isinstance(token_id, int) for token_id in token_ids)

        print("[3] Turkish text encoding: OK")

        # 4. Encode / decode round trip
        decoded = tokenizer.decode(token_ids)

        assert decoded == text

        print("[4] Encode / decode round trip: OK")

        # 5. Special token encoding
        special_ids = tokenizer.encode(
            "<|user|>Merhaba<|assistant|>"
        )

        assert tokenizer.user_token_id in special_ids
        assert tokenizer.assistant_token_id in special_ids

        print("[5] Special token encoding: OK")

        # 6. Special token decoding
        decoded_special = tokenizer.decode(
            special_ids,
            skip_special_tokens=False,
        )

        assert "<|user|>" in decoded_special
        assert "<|assistant|>" in decoded_special

        print("[6] Special token decoding: OK")

        # 7. PyTorch tensor conversion
        tensor = tokenizer.encode_to_tensor(text)

        assert isinstance(tensor, torch.Tensor)
        assert tensor.dtype == torch.long
        assert tensor.ndim == 1
        assert tensor.numel() == len(token_ids)

        print("[7] PyTorch tensor conversion: OK")

        # 8. Save and reload
        saved_path = tokenizer_dir / "saved_tokenizer.json"

        tokenizer.save(saved_path)

        loaded_tokenizer = JarvisTokenizer.from_file(saved_path)

        assert loaded_tokenizer.get_vocab_size() == tokenizer.get_vocab_size()
        assert loaded_tokenizer.encode(text) == token_ids

        print("[8] Save and reload: OK")

        # 9. Single-file path support
        second_tokenizer = JarvisTokenizer.train(
            files=corpus_path,
            output_dir=temp_path / "single_file_test",
            vocab_size=512,
        )

        assert second_tokenizer.get_vocab_size() > 0

        print("[9] Single-file training input: OK")

        # 10. Invalid input validation
        try:
            tokenizer.encode(123)
            raise AssertionError("Invalid encode input was accepted.")
        except TypeError:
            pass

        try:
            tokenizer.decode([-1])
            raise AssertionError("Invalid token ID was accepted.")
        except ValueError:
            pass

        try:
            tokenizer.decode([1.5])
            raise AssertionError("Non-integer token ID was accepted.")
        except TypeError:
            pass

        print("[10] Invalid input validation: OK")

    print("=" * 60)
    print("ALL TOKENIZER TESTS PASSED")
    print("=" * 60)


if __name__ == "__main__":
    run_smoke_tests()
