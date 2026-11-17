
import json
import random
from pathlib import Path


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

SOURCES = {
    "Atlas": BASE_DIR / "data" / "corpus" / "source" / "GeziNotlari" / "atlasdergisi.jsonl",
    "Wikipedia": BASE_DIR / "data" / "corpus" / "source" / "wikipedia" / "train.jsonl",
}

OUTPUT_DIR = BASE_DIR / "data" / "corpus"

TRAIN_OUTPUT_FILE = OUTPUT_DIR / "train_corpus.txt"
VAL_OUTPUT_FILE = OUTPUT_DIR / "val_corpus.txt"

MIN_DOCUMENT_LENGTH = 200

VALIDATION_RATIO = 0.02
SPLIT_SEED = 42


# ============================================================
# TEXT PROCESSING
# ============================================================

def clean_text(value):
    """Normalize whitespace in a text field."""

    if not isinstance(value, str):
        return ""

    return " ".join(value.split())


def process_source(source_name, source_path, seen):
    """Read, clean and deduplicate documents from one source."""

    if not source_path.exists():
        raise FileNotFoundError(
            f"Kaynak bulunamadı: {source_path}"
        )

    documents = []

    stats = {
        "records": 0,
        "used": 0,
        "short": 0,
        "duplicates": 0,
        "invalid": 0,
    }

    with source_path.open("r", encoding="utf-8") as file:

        for line in file:

            if not line.strip():
                continue

            stats["records"] += 1

            try:
                record = json.loads(line)

            except json.JSONDecodeError:
                stats["invalid"] += 1
                continue

            if not isinstance(record, dict):
                stats["invalid"] += 1
                continue

            title = clean_text(record.get("title", ""))
            text = clean_text(record.get("text", ""))

            if not text:
                stats["invalid"] += 1
                continue

            if len(text) < MIN_DOCUMENT_LENGTH:
                stats["short"] += 1
                continue

            document = (
                f"{title}\n{text}"
                if title
                else text
            )

            fingerprint = document.casefold()

            if fingerprint in seen:
                stats["duplicates"] += 1
                continue

            seen.add(fingerprint)

            documents.append(document)
            stats["used"] += 1

    return documents, stats


# ============================================================
# TRAIN / VALIDATION SPLIT
# ============================================================

def split_documents(documents):
    """
    Deterministically shuffle and split documents.

    Validation documents are kept separate from training
    documents to avoid document-level data leakage.
    """

    if len(documents) < 2:
        raise ValueError(
            "Train/validation ayrımı için en az iki belge gerekli."
        )

    shuffled_documents = list(documents)

    rng = random.Random(SPLIT_SEED)
    rng.shuffle(shuffled_documents)

    val_count = max(
        1,
        int(len(shuffled_documents) * VALIDATION_RATIO),
    )

    if val_count >= len(shuffled_documents):
        val_count = len(shuffled_documents) - 1

    val_documents = shuffled_documents[:val_count]
    train_documents = shuffled_documents[val_count:]

    return train_documents, val_documents


# ============================================================
# WRITE CORPUS
# ============================================================

def write_corpus(documents, output_path):
    """Write documents separated by blank lines."""

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with output_path.open(
        "w",
        encoding="utf-8",
        newline="\n",
    ) as file:

        for document in documents:
            file.write(document + "\n\n")

    return {
        "documents": len(documents),
        "characters": sum(len(doc) for doc in documents),
        "words": sum(len(doc.split()) for doc in documents),
        "size_mb": output_path.stat().st_size / (1024 * 1024),
    }


# ============================================================
# MAIN
# ============================================================

def main():

    all_documents = []
    seen = set()

    print("=" * 60)
    print("JARVIS TÜRKÇE CORPUS HAZIRLAMA")
    print("=" * 60)

    for source_name, source_path in SOURCES.items():

        print(f"\nİşleniyor: {source_name}")

        documents, stats = process_source(
            source_name,
            source_path,
            seen,
        )

        all_documents.extend(documents)

        print(f"  Toplam kayıt : {stats['records']:,}")
        print(f"  Kullanılan   : {stats['used']:,}")
        print(f"  Kısa metin   : {stats['short']:,}")
        print(f"  Tekrar       : {stats['duplicates']:,}")
        print(f"  Geçersiz     : {stats['invalid']:,}")

    if len(all_documents) < 2:
        raise ValueError(
            "Train/validation ayrımı için yeterli belge bulunamadı."
        )

    print("\nBelgeler karıştırılıyor ve ayrılıyor...")

    train_documents, val_documents = split_documents(
        all_documents
    )

    train_stats = write_corpus(
        train_documents,
        TRAIN_OUTPUT_FILE,
    )

    val_stats = write_corpus(
        val_documents,
        VAL_OUTPUT_FILE,
    )

    total_documents = (
        train_stats["documents"]
        + val_stats["documents"]
    )

    print("\n" + "=" * 60)
    print("JARVIS CORPUS RAPORU")
    print("=" * 60)

    print(f"Toplam belge       : {total_documents:,}")
    print(f"Split seed         : {SPLIT_SEED}")
    print(f"Validation oranı   : %{VALIDATION_RATIO * 100:.1f}")

    print("\n[TRAIN]")

    print(f"Belge              : {train_stats['documents']:,}")
    print(f"Karakter           : {train_stats['characters']:,}")
    print(f"Kelime             : {train_stats['words']:,}")
    print(f"Dosya boyutu       : {train_stats['size_mb']:.2f} MB")
    print(f"Dosya              : {TRAIN_OUTPUT_FILE}")

    print("\n[VALIDATION]")

    print(f"Belge              : {val_stats['documents']:,}")
    print(f"Karakter           : {val_stats['characters']:,}")
    print(f"Kelime             : {val_stats['words']:,}")
    print(f"Dosya boyutu       : {val_stats['size_mb']:.2f} MB")
    print(f"Dosya              : {VAL_OUTPUT_FILE}")

    print("\n" + "=" * 60)
    print("CORPUS HAZIR")
    print("=" * 60)

    print("\nEğitim örneği:")
    print(train_documents[0][:400])

    print("\nValidation örneği:")
    print(val_documents[0][:400])


if __name__ == "__main__":
    main()
