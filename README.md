# JARVIS — Turkish Knowledge Assistant & Experimental Decoder-Only Transformer

JARVIS is a Turkish-focused AI project built around two components:

- A **local knowledge retrieval assistant** that answers questions using a curated Turkish knowledge base.
- An **experimental decoder-only Transformer language model**, implemented from scratch in PyTorch, with custom Turkish tokenization and training pipelines.

The project explores the development of Turkish NLP systems, Transformer architectures, instruction tuning, and local information retrieval.

> **Current status:** The local knowledge retrieval assistant is the working default interface. The Transformer is an experimental research component and is not currently used to generate responses in the default chat application.

---

## Features

### Local Knowledge Assistant

- BM25-based lexical information retrieval.
- Turkish text normalization and tokenization.
- Local JSONL knowledge base.
- Relevance scoring and query coverage checks.
- Abstains when the knowledge base does not contain a sufficiently relevant answer.
- No external API or hosted AI service required.
- Runs locally using Python's standard library.

### Experimental Transformer

- Decoder-only GPT-style architecture implemented in PyTorch.
- Custom Turkish BPE tokenizer.
- Causal self-attention.
- Pretraining and instruction-tuning pipelines.
- Assistant-only loss masking during instruction tuning.
- Dynamic batch padding.
- Checkpoint and validation-loss handling.
- Temperature, top-k, and top-p sampling support in the experimental generation pipeline.

---

## Architecture

### Default Chat Pipeline

The default chat application uses information retrieval rather than generative language modeling.

```text
User Query
    |
    v
Text Normalization
    |
    v
Tokenization
    |
    v
BM25 Retrieval
    |
    v
Relevance & Coverage Checks
    |
    +------ Relevant Match ------> Retrieved Answer
    |
    +------ Weak Match ----------> Abstain
```

### Experimental Language Model

The separate language-model component follows a decoder-only Transformer design.

```text
Token IDs
    |
    v
Token & Positional Embeddings
    |
    v
Transformer Blocks
    |
    v
Layer Normalization
    |
    v
Language Modeling Head
    |
    v
Next-Token Logits
```

The experimental model is independent of the default BM25 chat pipeline.

---

## Project Structure

```text
JARVIS/
├── README.md
├── .gitignore
│
└── llm/
    ├── attention.py
    ├── embeddings.py
    ├── transformer_block.py
    ├── model.py
    ├── tokenizer.py
    ├── generate.py
    │
    ├── dataset.py
    ├── chat_dataset.py
    ├── data_generator.py
    ├── prepare_corpus.py
    ├── split_dataset.py
    │
    ├── train.py
    ├── finetune.py
    │
    ├── knowledge_base.py
    ├── chat.py
    │
    ├── tokenizer/
    │   └── tokenizer.json
    │
    └── data/
        ├── jarvis_turkish.jsonl
        ├── jarvis_train.jsonl
        └── jarvis_val.jsonl
```

Large training corpora, model checkpoints, and generated artifacts are excluded from the repository.

---

## Quick Start

### Requirements

- Python 3.10 or later
- No external API key required for the default assistant

The default retrieval application uses Python's standard library.

### Run JARVIS

Clone the repository:

```bash
git clone https://github.com/Zoilista/JARVIS.git
cd JARVIS/llm
```

Start the interactive assistant:

```bash
python chat.py
```

You can also run the knowledge retrieval module directly:

```bash
python knowledge_base.py
```

### Example

```text
=======================================================
JARVIS — TURKISH KNOWLEDGE ASSISTANT
=======================================================

You: Denetimsiz öğrenme nedir?

JARVIS: Denetimsiz öğrenme, etiketlenmemiş verilerde
gizli örüntüleri ve yapıları keşfetmeyi amaçlayan
makine öğrenmesi yaklaşımıdır.
```

The exact answer depends on the records available in the local knowledge base.

---

## Knowledge Base

The assistant retrieves answers from:

```text
llm/data/jarvis_turkish.jsonl
```

Each record contains structured question-and-answer information and associated metadata.

The retrieval system:

1. Normalizes the incoming question.
2. Tokenizes the query and knowledge records.
3. Calculates BM25 relevance scores.
4. Evaluates query coverage.
5. Returns the best matching answer when relevance thresholds are met.

If a question does not have a sufficiently relevant match, JARVIS reports that it could not find enough information.

**Current limitation:** BM25 is lexical retrieval. It does not provide semantic understanding or generate new knowledge like a large language model.

---

## Experimental Transformer Model

JARVIS also includes a custom decoder-only Transformer implementation.

The experimental model development pipeline includes:

- Custom Turkish BPE tokenization.
- Text corpus preparation.
- Pretraining dataset generation.
- Instruction dataset preparation.
- Assistant-only loss masking.
- Training and validation loops.
- Checkpoint management.
- Autoregressive text generation.

The default experimental configuration used during development includes:

| Parameter | Value |
|---|---:|
| Architecture | Decoder-only Transformer |
| Embedding dimension | 256 |
| Attention heads | 4 |
| Transformer layers | 4 |
| Vocabulary size | 16,000 |
| Maximum sequence length | 256 |

These values describe the experimental configuration, not a production-scale language model.

**Model status:** The Transformer training pipeline is implemented, but the current model has not achieved reliable Turkish text generation quality. Its generated responses should therefore be treated as experimental rather than production-ready.

The model weights and large pretraining corpus are not included in this repository.

---

## Technologies

| Technology | Purpose |
|---|---|
| Python | Core implementation |
| PyTorch | Transformer architecture and training |
| Custom BPE Tokenizer | Turkish text tokenization |
| BM25 | Local knowledge retrieval |
| JSONL | Knowledge and instruction datasets |
| NumPy | Numerical operations |

---

## Project Goals

JARVIS is an ongoing exploration of:

- Building Transformer architectures from scratch.
- Understanding language-model training and evaluation.
- Developing Turkish NLP pipelines.
- Comparing generative language modeling with information retrieval.
- Building local AI applications without relying on hosted inference APIs.

---

## Limitations & Future Work

Current limitations:

- The default assistant is limited to the contents of its knowledge base.
- BM25 retrieval is based on lexical matching rather than semantic embeddings.
- The experimental Transformer does not yet produce reliable conversational responses.
- Large training datasets and model checkpoints are not distributed with the repository.

Potential future improvements:

- Semantic retrieval and embedding-based search.
- Expansion and evaluation of the Turkish knowledge base.
- Improved Transformer training and generation quality.
- Retrieval-augmented generation.
- A graphical interface for the local assistant.

---

## License

No license has been specified yet.
