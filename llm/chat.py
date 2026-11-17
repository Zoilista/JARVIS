
"""
chat.py
=======

Interactive terminal interface for JARVIS.

The default assistant uses local BM25 knowledge retrieval.
The experimental Transformer model remains in the project
but is not used for default responses.

Run:
    python chat.py
    python chat.py --no-color
    python chat.py --min-coverage 0.80
    python chat.py --data data/jarvis_turkish.jsonl
"""

import argparse
import sys
from pathlib import Path

from knowledge_base import KnowledgeBase


# ============================================================
# PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

DEFAULT_DATA = BASE_DIR / "data" / "jarvis_turkish.jsonl"


# ============================================================
# ANSI COLORS
# ============================================================

class Color:
    enabled = True

    RESET = "\033[0m"
    BOLD = "\033[1m"
    DIM = "\033[2m"
    CYAN = "\033[96m"
    GREEN = "\033[92m"
    YELLOW = "\033[93m"
    RED = "\033[91m"

    @classmethod
    def wrap(cls, text: str, *codes: str) -> str:
        if not cls.enabled:
            return text

        return "".join(codes) + text + cls.RESET


C = Color


# ============================================================
# BANNER
# ============================================================

BANNER = r"""
     ██╗ █████╗ ██████╗ ██╗   ██╗██╗███████╗
     ██║██╔══██╗██╔══██╗██║   ██║██║██╔════╝
     ██║███████║██████╔╝██║   ██║██║███████╗
██   ██║██╔══██╗██╔══██╗╚██╗ ██╔╝██║╚════██║
╚█████╔╝██║  ██║██║  ██║ ╚████╔╝ ██║███████║
 ╚════╝ ╚═╝  ╚═╝╚═╝  ╚═╝  ╚═══╝  ╚═╝╚══════╝
"""


def print_banner(record_count: int) -> None:
    print(C.wrap(BANNER, C.CYAN, C.BOLD))

    print(
        C.wrap(
            "  JARVIS - Turkish Knowledge Assistant",
            C.CYAN,
            C.BOLD,
        )
    )

    print(C.wrap("  " + "-" * 48, C.DIM))
    print(C.wrap("  Engine     : BM25 Local Retrieval", C.DIM))
    print(C.wrap(f"  Knowledge  : {record_count} records", C.DIM))
    print(C.wrap("  Language   : Turkish / English terms", C.DIM))
    print(C.wrap("  " + "-" * 48, C.DIM))
    print(
        C.wrap(
            "  Type 'exit' or 'quit' to close JARVIS.",
            C.DIM,
        )
    )
    print()


# ============================================================
# ARGUMENT PARSER
# ============================================================

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="JARVIS local knowledge assistant"
    )

    parser.add_argument(
        "--data",
        type=str,
        default=str(DEFAULT_DATA),
        help="Path to the JSONL knowledge dataset.",
    )

    parser.add_argument(
        "--min-score",
        type=float,
        default=1.0,
        help="Minimum BM25 relevance score.",
    )

    parser.add_argument(
        "--min-coverage",
        type=float,
        default=0.80,
        help="Minimum query term coverage (0 to 1).",
    )

    parser.add_argument(
        "--no-color",
        action="store_true",
        help="Disable terminal colors.",
    )

    return parser.parse_args()


# ============================================================
# ARGUMENT VALIDATION
# ============================================================

def validate_args(args: argparse.Namespace) -> None:
    if args.min_score < 0:
        raise ValueError(
            "Minimum score cannot be negative."
        )

    if not 0 <= args.min_coverage <= 1:
        raise ValueError(
            "Minimum coverage must be between 0 and 1."
        )


# ============================================================
# RESPONSE HANDLING
# ============================================================

def answer_question(
    knowledge: KnowledgeBase,
    question: str,
    min_score: float,
    min_coverage: float,
) -> None:
    result = knowledge.answer(
        question,
        min_score=min_score,
        min_coverage=min_coverage,
    )

    if result is None:
        print(
            C.wrap(
                "  Bu konuda bilgi bankamda yeterli "
                "bir eşleşme bulamadım.",
                C.YELLOW,
            )
        )
        return

    print(
        C.wrap(
            f"  {result.answer}",
            C.GREEN,
        )
    )

    print(
        C.wrap(
            f"\n  [Kaynak: {result.category}]"
            f" [Eşleşme: {result.score:.2f}]"
            f" [Kapsama: {result.coverage:.0%}]",
            C.DIM,
        )
    )


# ============================================================
# MAIN
# ============================================================

def main() -> None:
    args = parse_args()

    C.enabled = not args.no_color

    try:
        validate_args(args)

        data_path = Path(args.data)

        if not data_path.is_absolute():
            data_path = BASE_DIR / data_path

        print(
            C.wrap(
                "\n  JARVIS bilgi bankasi yukleniyor...",
                C.DIM,
            )
        )

        knowledge = KnowledgeBase(
            data_path=data_path,
        )

    except (
        FileNotFoundError,
        ValueError,
        OSError,
    ) as error:
        print(
            C.wrap(
                f"\n  [BASLATMA HATASI] {error}\n",
                C.RED,
                C.BOLD,
            ),
            file=sys.stderr,
        )
        sys.exit(1)

    print_banner(len(knowledge.items))

    user_label = C.wrap(
        "  [ Siz    ] ",
        C.YELLOW,
        C.BOLD,
    )

    jarvis_label = C.wrap(
        "  [ Jarvis ] ",
        C.CYAN,
        C.BOLD,
    )

    while True:
        try:
            print(user_label, end="", flush=True)
            user_input = input().strip()

        except (KeyboardInterrupt, EOFError):
            print(
                C.wrap(
                    "\n\n  JARVIS kapatiliyor. Gorusuruz.\n",
                    C.CYAN,
                )
            )
            break

        if user_input.casefold() in {
            "exit",
            "quit",
            "q",
            "çıkış",
            "cikis",
            "kapat",
        }:
            print(
                C.wrap(
                    "\n  JARVIS kapatiliyor. Gorusuruz.\n",
                    C.CYAN,
                )
            )
            break

        if not user_input:
            continue

        print(jarvis_label, end="", flush=True)

        try:
            answer_question(
                knowledge=knowledge,
                question=user_input,
                min_score=args.min_score,
                min_coverage=args.min_coverage,
            )

        except (ValueError, TypeError, RuntimeError) as error:
            print(
                C.wrap(
                    f"  [CEVAP HATASI] {error}",
                    C.RED,
                )
            )

        print()


# ============================================================
# ENTRYPOINT
# ============================================================

if __name__ == "__main__":
    main()
