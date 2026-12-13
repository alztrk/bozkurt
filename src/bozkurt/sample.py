"""Checkpoint'ten metin ornegi uretir (Python sozlugu ile kodlar/cozer)."""

import argparse
from pathlib import Path

import torch

from bozkurt.dataset import BOS_ID, Vocab, fingerprint_of_vocab
from bozkurt.evaluate import load_model


def decode_text(data: bytes) -> str:
    """UTF-8 cozumu; sondaki eksik karakteri atar, ortadaki hatayi firlatir."""
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError as error:
        if "unexpected end of data" in error.reason and error.start >= len(data) - 3:
            return data[: error.start].decode("utf-8")
        raise


def generate_sample(
    checkpoint: Path,
    vocab_path: Path,
    prompt: str,
    max_new_tokens: int = 32,
    temperature: float = 0.0,
    top_k: int | None = None,
    seed: int = 0,
    device_name: str = "cuda" if torch.cuda.is_available() else "cpu",
) -> str:
    device = torch.device(device_name)
    vocab = Vocab.load(vocab_path)
    model, payload = load_model(checkpoint, device)
    expected = payload.get("vocab_fingerprint")
    if expected is not None and expected != fingerprint_of_vocab(vocab_path):
        raise ValueError("sozluk parmak izi checkpoint ile uyusmuyor")
    torch.manual_seed(seed)
    prompt_ids = [BOS_ID, *vocab.encode(prompt)]
    input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    generated = model.generate(
        input_ids,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_k=top_k,
    )
    return decode_text(vocab.decode_bytes(generated[0].tolist()))


def main() -> None:
    parser = argparse.ArgumentParser(description="Ornek metin uretimi.")
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("prompt")
    parser.add_argument("--vocab", type=Path, default=Path("data/tokenizer_16k_v2.vocab"))
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-k", type=int)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    print(
        generate_sample(
            args.checkpoint, args.vocab, args.prompt,
            max_new_tokens=args.max_new_tokens, temperature=args.temperature,
            top_k=args.top_k, seed=args.seed, device_name=args.device,
        )
    )


if __name__ == "__main__":
    main()
