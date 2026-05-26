# JARVIS — Turkish Instruction-Following LLM

A decoder-only Transformer language model (GPT-style) built **from scratch in PyTorch**, fine-tuned on a synthetic Turkish instruction dataset to act as a conversational AI assistant.

---

## Architecture

```
TokenIDs → InputWrapper → [TransformerBlock × N] → LayerNorm → lm_head → logits
```

| Component | Details |
|---|---|
| Architecture | Decoder-only Transformer (GPT-style) |
| Attention | Multi-Head Causal Self-Attention |
| Normalization | Pre-Layer Normalization |
| Activation | GELU |
| Positional Encoding | Fixed Sinusoidal |
| Weight Tying | `lm_head.weight` shared with `token_embedding.weight` |
| Tokenizer | GPT-2 BPE via `tiktoken` |

---

## Project Structure

```
JARVIS/
├── llm/
│   ├── embeddings.py        # TokenEmbedding + PositionalEncoding + InputWrapper
│   ├── attention.py         # MultiHeadAttention (scaled dot-product)
│   ├── transformer_block.py # FeedForward + TransformerBlock (Pre-LN)
│   ├── model.py             # JarvisLM (full model assembly + weight init)
│   ├── generate.py          # Inference engine (temperature / top-k / top-p)
│   ├── dataset.py           # Pretraining DataLoader (raw text → token chunks)
│   ├── data_generator.py    # Synthetic Turkish instruction dataset factory
│   ├── chat_dataset.py      # Instruction-tuning dataset with prompt masking
│   ├── train.py             # Training loop (pretraining + instruction tuning)
│   ├── chat.py              # Interactive terminal chat interface
│   └── data/
│       └── jarvis_turkish.jsonl   # 500-row synthetic Turkish instruction dataset
└── .gitignore
```

---

## Quickstart

### 1. Install dependencies
```bash
pip install torch tiktoken
```

### 2. Generate synthetic Turkish training data
```bash
python llm/data_generator.py
# Produces: llm/data/jarvis_turkish.jsonl  (500 rows, ~38K tokens)
```

### 3. Run instruction tuning
```python
from train import TrainConfig, train_chat

cfg = TrainConfig(
    vocab_size=50_257, d_model=768, num_heads=12, num_layers=12,
    max_seq_len=512, dropout_rate=0.1, batch_size=8,
    max_lr=3e-4, min_lr=3e-5, warmup_steps=100, max_steps=5_000,
    checkpoint_dir="checkpoints",
)
model = train_chat(jsonl_path="llm/data/jarvis_turkish.jsonl", cfg=cfg)
```

### 4. Chat with Jarvis
```bash
python llm/chat.py --checkpoint checkpoints/final_chat_model.pt
```

```
[ Siz    ] Jarvis, ışıkları aç.
[ Jarvis ] Tabii efendim. Oturma odası ışıkları açıldı. Başka bir emriniz var mı?
```

---

## Chat Template

Every prompt is wrapped in this template (must match training exactly):

```
<|user|>
{user_input}
<|assistant|>
{response}<|endoftext|>
```

---

## Training Features

- **AdamW** with selective weight decay (skips biases + LayerNorm params)
- **Linear warmup + cosine decay** LR schedule
- **Gradient clipping** (`clip_grad_norm_`)
- **Prompt masking** — `y = -100` for all `<|user|>` tokens (only assistant tokens generate loss)
- **Dynamic padding** `collate_fn` (pad to longest sequence per batch)
- **Checkpoint saving** (best validation loss + periodic interval)

---

## Scaling Up

To train a production-quality model, increase:

```python
cfg = TrainConfig(
    d_model      = 768,      # GPT-2 small
    num_heads    = 12,
    num_layers   = 12,
    max_seq_len  = 1024,
    max_steps    = 300_000,
)
```

Pair with a large Turkish corpus (e.g., Turkish Wikipedia, OSCAR) for pretraining, then instruction-tune with `train_chat()` on an expanded JSONL dataset generated via `data_generator.py`'s OLLAMA/OpenAI API backend.

---

## License

MIT
