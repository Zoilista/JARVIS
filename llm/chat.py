"""
chat.py
=======
Interactive terminal chat interface for JarvisLM.

Run:
    python chat.py
    python chat.py --checkpoint checkpoints/best_chat_model.pt
    python chat.py --temperature 0.8 --top_k 40 --max_new_tokens 200
    python chat.py --no-color   (for terminals without ANSI support)

Architecture:
    1. Load JarvisLM from checkpoint
    2. Enter the interactive loop
    3. Wrap each user message in the training chat template
    4. Build the full context (optionally multi-turn)
    5. Stream tokens to the terminal as they are generated
    6. Stop at <|endoftext|> or max_new_tokens

The chat template is IDENTICAL to the one used in chat_dataset.py:

    <|user|>\n{user_input}\n<|assistant|>\n

Matching the template exactly is critical — even one character difference
shifts the token boundary and causes the model to produce garbage, because
the model has only seen the training template pattern during fine-tuning.
"""

import argparse
import os
import sys
from typing import Optional

import torch
import torch.nn.functional as F
import tiktoken

from model import JarvisLM
from chat_dataset import USER_TOKEN, ASSISTANT_TOKEN, EOT_TOKEN
from generate import apply_temperature, apply_top_k, apply_top_p


# ──────────────────────────────────────────────────────────────────────────────
# ANSI colour helpers  (can be disabled with --no-color)
# ──────────────────────────────────────────────────────────────────────────────

class _Color:
    """Thin ANSI escape-code wrapper. Disable by setting enabled=False."""
    enabled: bool = True

    # Text colours
    RESET   = "\033[0m"
    BOLD    = "\033[1m"
    DIM     = "\033[2m"
    CYAN    = "\033[96m"
    GREEN   = "\033[92m"
    YELLOW  = "\033[93m"
    MAGENTA = "\033[95m"
    RED     = "\033[91m"
    WHITE   = "\033[97m"

    @classmethod
    def wrap(cls, text: str, *codes: str) -> str:
        """Wrap text with ANSI codes if colour is enabled, else return raw text."""
        if not cls.enabled:
            return text
        return "".join(codes) + text + cls.RESET


C = _Color   # Shorthand alias used throughout


# ──────────────────────────────────────────────────────────────────────────────
# Banner
# ──────────────────────────────────────────────────────────────────────────────

BANNER = r"""
     ██╗ █████╗ ██████╗ ██╗   ██╗██╗███████╗
     ██║██╔══██╗██╔══██╗██║   ██║██║██╔════╝
     ██║███████║██████╔╝██║   ██║██║███████╗
██   ██║██╔══██║██╔══██╗╚██╗ ██╔╝██║╚════██║
╚█████╔╝██║  ██║██║  ██║ ╚████╔╝ ██║███████║
 ╚════╝ ╚═╝  ╚═╝╚═╝  ╚═╝  ╚═══╝  ╚═╝╚══════╝
"""


def print_banner(cfg: dict) -> None:
    """Print the startup banner with model info."""
    print(C.wrap(BANNER, C.CYAN, C.BOLD))
    print(C.wrap("  Yapay Zeka Asistani — JarvisLM", C.CYAN, C.BOLD))
    print(C.wrap("  " + "─" * 48, C.DIM))
    print(C.wrap(f"  Checkpoint : {cfg['checkpoint']}", C.DIM))
    print(C.wrap(f"  Device     : {cfg['device']}", C.DIM))
    print(C.wrap(f"  Params     : {cfg['params']:,}", C.DIM))
    print(C.wrap(f"  Temp={cfg['temperature']}  top_k={cfg['top_k']}  top_p={cfg['top_p']}", C.DIM))
    print(C.wrap("  " + "─" * 48, C.DIM))
    print(C.wrap("  'quit' veya 'exit' yazarak cikabilirsiniz.", C.DIM))
    print(C.wrap("  Ctrl+C ile de cikabilirsiniz.\n", C.DIM))


# ──────────────────────────────────────────────────────────────────────────────
# Model loading
# ──────────────────────────────────────────────────────────────────────────────

def load_model(checkpoint_path: str, device: torch.device) -> JarvisLM:
    """
    Load a JarvisLM checkpoint and return the model in eval mode.

    The checkpoint must contain:
        "model_state"  : model.state_dict()
        "config"       : the TrainConfig.__dict__ used to build the model

    Args:
        checkpoint_path (str):          Path to the .pt file.
        device          (torch.device): Device to load the model onto.

    Returns:
        JarvisLM: Model in eval() mode on `device`.

    Raises:
        FileNotFoundError: If the checkpoint file does not exist.
        KeyError:          If the checkpoint is missing required keys.
    """
    if not os.path.isfile(checkpoint_path):
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}\n"
            f"Run train.py first to produce a checkpoint, or pass "
            f"--checkpoint <path> to specify a different file."
        )

    print(C.wrap(f"  Loading checkpoint: {checkpoint_path} ...", C.DIM))

    # Load onto CPU first — avoids VRAM fragmentation when the checkpoint was
    # saved on a different GPU. We move to the target device after construction.
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)

    cfg = ckpt["config"]
    model = JarvisLM(
        vocab_size   = cfg["vocab_size"],
        d_model      = cfg["d_model"],
        num_heads    = cfg["num_heads"],
        num_layers   = cfg["num_layers"],
        max_seq_len  = cfg["max_seq_len"],
        dropout_rate = 0.0,   # Always 0 for inference — no stochastic dropout
    )

    model.load_state_dict(ckpt["model_state"])
    model.to(device)
    model.eval()

    step     = ckpt.get("step",     "?")
    val_loss = ckpt.get("val_loss", float("inf"))
    print(C.wrap(
        f"  Loaded  step={step}  val_loss={val_loss:.4f}"
        f"  params={model.count_parameters():,}",
        C.DIM,
    ))
    return model


# ──────────────────────────────────────────────────────────────────────────────
# Chat template
# ──────────────────────────────────────────────────────────────────────────────

def build_prompt(user_input: str) -> str:
    """
    Wrap the user's raw input in the training chat template.

    This MUST be identical to the template used in chat_dataset.py:
        format_chat(instruction, input_ctx="", output="")

    Template:
        <|user|>\\n{user_input}\\n<|assistant|>\\n

    The trailing \\n after <|assistant|> is the signal the model learned to
    continue from — it represents "start of the assistant's response".

    Args:
        user_input (str): Raw text from the user.

    Returns:
        str: Formatted prompt string, not yet tokenised.
    """
    return f"{USER_TOKEN}\n{user_input}\n{ASSISTANT_TOKEN}\n"


# ──────────────────────────────────────────────────────────────────────────────
# Streaming generation
# ──────────────────────────────────────────────────────────────────────────────

@torch.no_grad()
def stream_generate(
    model:          JarvisLM,
    idx:            torch.Tensor,       # [1, prompt_len]
    enc:            tiktoken.Encoding,
    max_new_tokens: int,
    temperature:    float,
    top_k:          Optional[int],
    top_p:          Optional[float],
    eot_id:         int = 50256,
) -> str:
    """
    Generate tokens one at a time, decode each token, and print it immediately.

    Streaming approach:
        Rather than waiting for the full sequence then decoding everything,
        we decode and print each new token as it is sampled.  This gives the
        user instant visual feedback — the response appears word-by-word like
        a real chat interface.

    Stopping condition:
        Generation stops when:
          (a) max_new_tokens is reached, OR
          (b) the model samples the <|endoftext|> token (id 50256 in GPT-2 BPE)

    Partial UTF-8 handling:
        tiktoken may produce incomplete UTF-8 sequences for multi-byte characters
        (e.g., Turkish letters ç ş ğ ı ö ü) when decoding single tokens.
        We accumulate pending bytes and decode only when we have a valid codepoint,
        printing '?' for irrecoverable sequences.

    Args:
        model          : JarvisLM in eval mode.
        idx            : Prompt token IDs, shape [1, S].
        enc            : tiktoken encoding (for single-token decode).
        max_new_tokens : Max tokens to generate.
        temperature    : Sampling temperature.
        top_k          : Optional top-k filter.
        top_p          : Optional nucleus filter.
        eot_id         : Token ID for <|endoftext|>.

    Returns:
        str: The full generated response text (without the EOT token).
    """
    model.eval()
    generated_tokens: list[int] = []
    pending_bytes:    bytes      = b""    # Buffer for partial UTF-8 sequences

    for _ in range(max_new_tokens):

        # ── 1. Crop context to max_seq_len ────────────────────────────────────
        context = (
            idx if idx.size(1) <= model.max_seq_len
            else idx[:, -model.max_seq_len:]
        )

        # ── 2. Forward pass ───────────────────────────────────────────────────
        logits: torch.Tensor = model(context)[:, -1, :]    # [1, vocab_size]

        # ── 3. Sampling filters ───────────────────────────────────────────────
        logits = apply_temperature(logits, temperature)
        if top_k is not None:
            logits = apply_top_k(logits, top_k)
        if top_p is not None:
            logits = apply_top_p(logits, top_p)

        probs      = F.softmax(logits, dim=-1)
        next_token = torch.multinomial(probs, num_samples=1)   # [1, 1]

        token_id = next_token.item()

        # ── 4. Stop on EOT ────────────────────────────────────────────────────
        if token_id == eot_id:
            break

        # ── 5. Decode and stream token ────────────────────────────────────────
        # enc.decode_single_token_bytes() returns the raw bytes for one token.
        # We accumulate bytes and flush them only when we can decode valid UTF-8.
        token_bytes  = enc.decode_single_token_bytes(token_id)
        pending_bytes += token_bytes

        try:
            text_chunk = pending_bytes.decode("utf-8")
            pending_bytes = b""
            print(C.wrap(text_chunk, C.GREEN), end="", flush=True)
        except UnicodeDecodeError:
            # The bytes don't yet form a valid codepoint — wait for more tokens.
            # If the buffer grows too large, the token stream is corrupt.
            if len(pending_bytes) > 6:   # Max UTF-8 codepoint is 4 bytes
                print("?", end="", flush=True)
                pending_bytes = b""

        # ── 6. Append and continue ────────────────────────────────────────────
        generated_tokens.append(token_id)
        idx = torch.cat([idx, next_token], dim=1)

    # Flush any remaining bytes as '?' to signal broken encoding
    if pending_bytes:
        print("?", end="", flush=True)

    print()  # Newline after the full response
    return enc.decode(generated_tokens)


# ──────────────────────────────────────────────────────────────────────────────
# Device selection
# ──────────────────────────────────────────────────────────────────────────────

def get_device() -> torch.device:
    """Auto-select best available device: CUDA > MPS > CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# ──────────────────────────────────────────────────────────────────────────────
# Argument parser
# ──────────────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Interactive terminal chat with JarvisLM",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--checkpoint", "-c",
        type=str,
        default="e:/JARVIS/llm/checkpoints/final_chat_model.pt",
        help="Path to the .pt checkpoint file.",
    )
    parser.add_argument(
        "--temperature", "-t",
        type=float,
        default=0.7,
        help="Sampling temperature. Lower = more deterministic.",
    )
    parser.add_argument(
        "--top_k",
        type=int,
        default=50,
        help="Top-K filter. 0 to disable.",
    )
    parser.add_argument(
        "--top_p",
        type=float,
        default=0.9,
        help="Nucleus (Top-P) filter. 1.0 to disable.",
    )
    parser.add_argument(
        "--max_new_tokens", "-m",
        type=int,
        default=200,
        help="Maximum tokens to generate per response.",
    )
    parser.add_argument(
        "--no-color",
        action="store_true",
        help="Disable ANSI colour output (for terminals without support).",
    )
    parser.add_argument(
        "--encoding",
        type=str,
        default="gpt2",
        help="tiktoken encoding name (must match training).",
    )
    return parser.parse_args()


# ──────────────────────────────────────────────────────────────────────────────
# Main interactive loop
# ──────────────────────────────────────────────────────────────────────────────

def main() -> None:
    args   = parse_args()
    device = get_device()

    # Apply color preference
    C.enabled = not args.no_color

    # Resolve top_k = 0 to None (disabled)
    top_k: Optional[int]   = args.top_k if args.top_k > 0 else None
    top_p: Optional[float] = args.top_p if args.top_p < 1.0 else None

    # ── Load model ─────────────────────────────────────────────────────────────
    try:
        model = load_model(args.checkpoint, device)
    except (FileNotFoundError, KeyError) as e:
        print(C.wrap(f"\n  [HATA] {e}\n", C.RED, C.BOLD), file=sys.stderr)
        sys.exit(1)

    # ── Load tokenizer ─────────────────────────────────────────────────────────
    enc = tiktoken.get_encoding(args.encoding)
    eot_id = enc.eot_token   # 50256 for GPT-2 BPE

    # ── Print banner ───────────────────────────────────────────────────────────
    print_banner({
        "checkpoint":  args.checkpoint,
        "device":      str(device),
        "params":      model.count_parameters(),
        "temperature": args.temperature,
        "top_k":       top_k,
        "top_p":       top_p,
    })

    # ── User label ────────────────────────────────────────────────────────────
    user_label   = C.wrap("  [ Siz    ] ", C.YELLOW, C.BOLD)
    jarvis_label = C.wrap("  [ Jarvis ] ", C.CYAN,   C.BOLD)

    # ──────────────────────────────────────────────────────────────────────────
    # Interactive loop
    # ──────────────────────────────────────────────────────────────────────────
    while True:

        # ── 1. Get user input ──────────────────────────────────────────────────
        try:
            print(user_label, end="")
            user_input = input().strip()
        except (KeyboardInterrupt, EOFError):
            # Ctrl+C or Ctrl+D — graceful exit
            print(C.wrap("\n\n  Gorusuruz efendim. Jarvis kapaniyor...\n", C.CYAN))
            break

        # ── 2. Handle exit commands ────────────────────────────────────────────
        if user_input.lower() in {"quit", "exit", "q", "cikis", "kapat"}:
            print(C.wrap("\n  Gorusuruz efendim. Jarvis kapaniyor...\n", C.CYAN))
            break

        # ── 3. Skip empty input ────────────────────────────────────────────────
        if not user_input:
            continue

        # ── 4. Build and tokenise the prompt ──────────────────────────────────
        prompt_str    = build_prompt(user_input)
        prompt_ids    = enc.encode(prompt_str, allowed_special={EOT_TOKEN})
        prompt_tensor = torch.tensor(
            [prompt_ids], dtype=torch.long, device=device
        )   # [1, prompt_len]

        # ── 5. Guard against prompts that are already at max context ───────────
        if len(prompt_ids) >= model.max_seq_len:
            print(C.wrap(
                f"  [!] Girdiniz cok uzun ({len(prompt_ids)} token > "
                f"max {model.max_seq_len}). Lutfen kisaltin.",
                C.RED,
            ))
            continue

        # ── 6. Stream generation ───────────────────────────────────────────────
        print(jarvis_label, end="", flush=True)

        try:
            stream_generate(
                model          = model,
                idx            = prompt_tensor,
                enc            = enc,
                max_new_tokens = args.max_new_tokens,
                temperature    = args.temperature,
                top_k          = top_k,
                top_p          = top_p,
                eot_id         = eot_id,
            )
        except KeyboardInterrupt:
            # Allow Ctrl+C mid-generation to stop the current response
            # without exiting the chat loop.
            print(C.wrap("\n  [durduruldu]", C.DIM))

        print()   # Blank line between turns


# ──────────────────────────────────────────────────────────────────────────────
# Entrypoint
# ──────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    main()
