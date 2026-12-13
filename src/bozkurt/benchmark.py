"""Gercek adim (forward+geri yayilim+optimizer) benchmarki."""

import argparse
import time
from dataclasses import replace

import torch

from bozkurt.config import get_model_config
from bozkurt.dataset import TokenBatcher, load_shards, split_train_validation
from bozkurt.model.transformer import CausalTransformer
from bozkurt.train import chunked_cross_entropy, chunked_cross_entropy_from_hidden


def run_benchmark(
    model_size: str = "50m",
    steps: int = 10,
    warmup: int = 3,
    batch_size: int = 8,
    sequence_length: int | None = None,
    data_dir: str | None = None,
    compile_model: bool = False,
    compile_mode: str | None = None,
    chunked_head: bool = False,
    device_name: str = "cuda" if torch.cuda.is_available() else "cpu",
    seed: int = 41,
) -> dict:
    torch.manual_seed(seed)
    device = torch.device(device_name)
    config = get_model_config(model_size)
    if sequence_length is not None:
        # Azami uzunluk genisletilebilir (uzatma deneyleri icin runtime olcumu).
        config = replace(config, max_seq_len=sequence_length)
    model = CausalTransformer(config).to(device)
    if compile_model:
        model = torch.compile(model, mode=compile_mode) if compile_mode else torch.compile(model)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=3e-4, fused=(device.type == "cuda")
    )
    seq_len = config.max_seq_len

    batcher = None
    if data_dir is not None:
        shards, _ = split_train_validation(load_shards(data_dir))
        if not shards:
            shards = load_shards(data_dir)
        batcher = TokenBatcher(shards, seq_len, batch_size, mode="stream", seed=seed)

    def next_batch():
        if batcher is not None:
            inputs, targets = batcher.next_batch()
            return inputs.to(device), targets.to(device)
        ids = torch.randint(0, config.vocab_size, (batch_size, seq_len + 1), device=device)
        return ids[:, :-1], ids[:, 1:]

    def step_once() -> float:
        inputs, targets = next_batch()
        optimizer.zero_grad(set_to_none=True)
        ctx = (
            torch.autocast(device.type, dtype=torch.bfloat16)
            if device.type == "cuda"
            else torch.autocast(device.type, enabled=False)
        )
        with ctx:
            if chunked_head:
                hidden_states = model.hidden_states(inputs)
                loss = chunked_cross_entropy_from_hidden(
                    hidden_states, model.token_embedding.weight, targets,
                    softcap=config.final_logit_softcap,
                )
            else:
                logits = model(inputs)
                loss = chunked_cross_entropy(logits, targets)
        loss.backward()
        optimizer.step()
        return float(loss.item())

    model.train()
    for _ in range(warmup):
        step_once()
    if device.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    start = time.time()
    loss = 0.0
    for _ in range(steps):
        loss = step_once()
    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = max(time.time() - start, 1e-9)
    tokens = steps * batch_size * seq_len
    result = {
        "model_size": model_size,
        "tokens_per_second": tokens / elapsed,
        "final_loss": loss,
        "tokens": tokens,
    }
    if device.type == "cuda":
        result["peak_allocated_gib"] = torch.cuda.max_memory_allocated() / 1024**3
        result["peak_reserved_gib"] = torch.cuda.max_memory_reserved() / 1024**3
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Egitim adimi benchmarki.")
    parser.add_argument("--model-size", default="50m")
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--sequence-length", type=int)
    parser.add_argument("--data", type=str)
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=41)
    args = parser.parse_args()
    result = run_benchmark(
        model_size=args.model_size, steps=args.steps, warmup=args.warmup,
        batch_size=args.batch_size, sequence_length=args.sequence_length,
        data_dir=args.data, compile_model=args.compile,
        device_name=args.device, seed=args.seed,
    )
    print(result)


if __name__ == "__main__":
    main()
