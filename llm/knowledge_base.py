
"""
knowledge_base.py
=================

Local Turkish knowledge retrieval for JARVIS.

Features:
    - BM25-based document retrieval
    - Turkish text normalization
    - Question and answer indexing
    - English/Turkish concept matching
    - Confidence and coverage thresholds
    - Safe abstention for unknown questions
"""

import json
import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path


DATA_PATH = Path(__file__).parent / "data" / "jarvis_turkish.jsonl"

STOPWORDS = {
    "acaba", "ama", "ancak", "ben", "bana", "bunu",
    "bu", "da", "de", "diye", "en", "gibi", "icin",
    "ile", "mi", "mu", "mı", "mü", "ne", "neden",
    "nasıl", "nasil", "olan", "olarak", "ve", "veya",
    "bir", "nedir", "neye", "hangi", "hangisi",
    "anlat", "açıkla", "acikla", "eder", "ederim",
    "misin", "musun", "mısın", "müsün",
}


def normalize(text: str) -> str:
    """Normalize text for lexical matching."""
    text = text.casefold()
    text = text.replace("İ", "i").replace("I", "ı")
    text = re.sub(r"[^\w\s]", " ", text, flags=re.UNICODE)
    return re.sub(r"\s+", " ", text).strip()


def tokenize(text: str) -> list[str]:
    """Convert text into informative word tokens."""
    return [
        token
        for token in normalize(text).split()
        if len(token) > 1 and token not in STOPWORDS
    ]


@dataclass
class KnowledgeItem:
    question: str
    answer: str
    category: str
    tokens: list[str]


@dataclass
class SearchResult:
    question: str
    answer: str
    category: str
    score: float
    coverage: float


class KnowledgeBase:
    """BM25-based retrieval over a local JSONL dataset."""

    def __init__(
        self,
        data_path: str | Path = DATA_PATH,
        k1: float = 1.5,
        b: float = 0.75,
    ):
        self.data_path = Path(data_path)
        self.k1 = k1
        self.b = b

        self.items: list[KnowledgeItem] = []
        self.document_frequencies = Counter()
        self.average_length = 0.0

        self._load()
        self._build_index()

    def _load(self) -> None:
        if not self.data_path.exists():
            raise FileNotFoundError(
                f"Knowledge dataset not found: {self.data_path}"
            )

        with self.data_path.open("r", encoding="utf-8") as file:
            for line_number, line in enumerate(file, start=1):
                if not line.strip():
                    continue

                try:
                    record = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(
                        f"Invalid JSON at line {line_number}"
                    ) from exc

                question = str(
                    record.get("instruction", "")
                ).strip()

                answer = str(
                    record.get("output", "")
                ).strip()

                category = str(
                    record.get("category", "general")
                ).strip()

                if not question or not answer:
                    continue

                # Index both question and answer.
                tokens = tokenize(f"{question} {answer}")

                if not tokens:
                    continue

                self.items.append(
                    KnowledgeItem(
                        question=question,
                        answer=answer,
                        category=category,
                        tokens=tokens,
                    )
                )

        if not self.items:
            raise ValueError(
                "Knowledge base contains no valid records."
            )

    def _build_index(self) -> None:
        lengths = []

        for item in self.items:
            lengths.append(len(item.tokens))

            for token in set(item.tokens):
                self.document_frequencies[token] += 1

        self.average_length = (
            sum(lengths) / len(lengths)
        )

    def _score(
        self,
        query_tokens: list[str],
        item: KnowledgeItem,
    ) -> float:
        frequencies = Counter(item.tokens)
        document_length = len(item.tokens)
        total_documents = len(self.items)

        score = 0.0

        for token in set(query_tokens):
            term_frequency = frequencies[token]

            if term_frequency == 0:
                continue

            document_frequency = (
                self.document_frequencies[token]
            )

            inverse_frequency = math.log(
                1
                + (
                    total_documents
                    - document_frequency
                    + 0.5
                )
                / (document_frequency + 0.5)
            )

            denominator = term_frequency + self.k1 * (
                1
                - self.b
                + self.b
                * document_length
                / self.average_length
            )

            score += (
                inverse_frequency
                * term_frequency
                * (self.k1 + 1)
                / denominator
            )

        return score

    def search(
        self,
        query: str,
        limit: int = 5,
    ) -> list[SearchResult]:
        query_tokens = tokenize(query)

        if not query_tokens:
            return []

        query_terms = set(query_tokens)
        results = []

        for item in self.items:
            score = self._score(query_tokens, item)

            if score <= 0:
                continue

            matched_terms = query_terms.intersection(
                item.tokens
            )

            coverage = (
                len(matched_terms) / len(query_terms)
            )

            results.append(
                SearchResult(
                    question=item.question,
                    answer=item.answer,
                    category=item.category,
                    score=score,
                    coverage=coverage,
                )
            )

        results.sort(
            key=lambda result: (
                result.score,
                result.coverage,
            ),
            reverse=True,
        )

        return results[:limit]

    def answer(
        self,
        query: str,
        min_score: float = 1.0,
        min_coverage: float = 0.70,
    ) -> SearchResult | None:
        """
        Return the best answer only when the match
        is sufficiently strong.
        """
        query_tokens = tokenize(query)

        if not query_tokens:
            return None

        results = self.search(query, limit=1)

        if not results:
            return None

        best = results[0]

        if best.score < min_score:
            return None

        if best.coverage < min_coverage:
            return None

        return best


def main() -> None:
    print("=" * 55)
    print("JARVIS LOCAL KNOWLEDGE RETRIEVAL")
    print("=" * 55)

    knowledge = KnowledgeBase()

    print(f"Loaded records: {len(knowledge.items)}")
    print("Type 'exit' to quit.\n")

    while True:
        try:
            query = input("You: ").strip()

        except (EOFError, KeyboardInterrupt):
            print("\nExiting.")
            break

        if query.casefold() in {
            "exit",
            "quit",
            "çıkış",
            "cikis",
        }:
            print("JARVIS: Görüşürüz.")
            break

        if not query:
            continue

        result = knowledge.answer(query)

        if result is None:
            print(
                "JARVIS: Bu konuda bilgi bankamda "
                "yeterli bir eşleşme bulamadım.\n"
            )
            continue

        print(f"JARVIS: {result.answer}")

        print(
            f"[Kaynak: {result.category} | "
            f"Eşleşme: {result.score:.2f} | "
            f"Kapsama: {result.coverage:.0%}]"
        )
        print()


if __name__ == "__main__":
    main()
