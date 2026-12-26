"""DDP (multi-GPU / multi-rank) and validation-data unit tests using CPU gloo."""

from __future__ import annotations

import json
import multiprocessing as mp
import os
import struct
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch
import torch.distributed as dist
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel as DDP

from bozkurt.config import ModelConfig
from bozkurt.model.transformer import CausalTransformer
from bozkurt.train import TrainSettings, _setup_distributed, chunked_cross_entropy, train


def _write_btok(
    path: Path, tokens: list[int], vocab_size: int = 512, fingerprint: int = 7
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    header = struct.pack("<4sHHIQ", b"BTID", 2, 0, vocab_size, fingerprint)
    body = np.asarray(tokens, dtype="<u2").tobytes()
    path.write_bytes(header + body)


def _make_dataset(root: Path, shard_count: int = 4, seed: int = 0) -> Path:
    directory = root / "tokenized"
    directory.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    for shard_index in range(shard_count):
        tokens: list[int] = []
        for _ in range(6):
            doc = rng.integers(260, 512, size=80).tolist()
            tokens += [256, *doc, 257]
        _write_btok(directory / f"shard_{shard_index:05d}.btok", tokens)
    return directory


def _tiny_config() -> ModelConfig:
    return ModelConfig(
        d_model=32,
        n_layers=2,
        n_heads=4,
        ffn_dim=64,
        vocab_size=512,
        max_seq_len=16,
    )


def _worker_grad_parity(
    rank: int,
    world_size: int,
    init_uri: str,
    input_bytes: bytes,
    target_bytes: bytes,
    use_fused_ce: bool,
    grad_accum: int,
    out_path: str,
) -> None:
    dist.init_process_group(
        backend="gloo", init_method=init_uri, rank=rank, world_size=world_size
    )
    try:
        torch.manual_seed(123)
        config = _tiny_config()
        raw_model = CausalTransformer(config)
        ddp_model = DDP(raw_model)

        inputs_all = torch.from_numpy(
            np.frombuffer(input_bytes, dtype=np.int64).copy().reshape(4, 16)
        )
        targets_all = torch.from_numpy(
            np.frombuffer(target_bytes, dtype=np.int64).copy().reshape(4, 16)
        )
        per_rank = inputs_all.shape[0] // world_size
        local_x = inputs_all[rank * per_rank : (rank + 1) * per_rank]
        local_y = targets_all[rank * per_rank : (rank + 1) * per_rank]
        micro = per_rank // grad_accum

        raw_model.zero_grad(set_to_none=True)
        for idx in range(grad_accum):
            mx = local_x[idx * micro : (idx + 1) * micro]
            my = local_y[idx * micro : (idx + 1) * micro]
            sync_ctx = (
                ddp_model.no_sync()
                if idx < grad_accum - 1
                else torch.enable_grad()
            )
            with sync_ctx:
                if use_fused_ce:
                    hidden = ddp_model(mx, return_hidden=True)
                    logits = F.linear(
                        hidden.reshape(-1, hidden.shape[-1]),
                        raw_model.token_embedding.weight,
                    )
                    loss = F.cross_entropy(logits.float(), my.reshape(-1))
                else:
                    logits = ddp_model(mx)
                    loss = chunked_cross_entropy(logits, my)
                (loss / grad_accum).backward()

        if rank == 0:
            grads = {
                name: param.grad.detach().clone()
                for name, param in raw_model.named_parameters()
            }
            torch.save(grads, out_path)
    finally:
        dist.destroy_process_group()


def _install_fake_liger():
    def fake_fused(hidden, weight, labels, ignore_index=-100):
        logits = F.linear(hidden, weight)
        return F.cross_entropy(logits.float(), labels, ignore_index=ignore_index)

    pkg = types.ModuleType("liger_kernel")
    transformers_pkg = types.ModuleType("liger_kernel.transformers")
    functional_mod = types.ModuleType("liger_kernel.transformers.functional")
    functional_mod.liger_fused_linear_cross_entropy = fake_fused
    transformers_pkg.functional = functional_mod
    pkg.transformers = transformers_pkg
    names = (
        "liger_kernel",
        "liger_kernel.transformers",
        "liger_kernel.transformers.functional",
    )
    saved = {name: os.sys.modules.get(name) for name in names}
    os.sys.modules["liger_kernel"] = pkg
    os.sys.modules["liger_kernel.transformers"] = transformers_pkg
    os.sys.modules["liger_kernel.transformers.functional"] = functional_mod
    return saved


def _restore_modules(saved: dict) -> None:
    for name, previous in saved.items():
        if previous is None:
            os.sys.modules.pop(name, None)
        else:
            os.sys.modules[name] = previous


def _worker_train(
    rank: int,
    world_size: int,
    init_uri: str,
    kwargs: dict,
    use_fake_liger: bool,
    err_queue: mp.Queue,
) -> None:
    saved = _install_fake_liger() if use_fake_liger else None
    try:
        dist.init_process_group(
            backend="gloo", init_method=init_uri, rank=rank, world_size=world_size
        )
        env_patch = {
            "WORLD_SIZE": str(world_size),
            "RANK": str(rank),
            "LOCAL_RANK": str(rank),
        }
        with mock.patch.dict(os.environ, env_patch, clear=False):
            settings = TrainSettings(**kwargs)
            train(settings)
    except BaseException as exc:  # noqa: BLE001
        err_queue.put((rank, type(exc).__name__, str(exc)))
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()
        if saved is not None:
            _restore_modules(saved)


class DDPTests(unittest.TestCase):
    def test_return_hidden_matches_hidden_states_and_rejects_cache(self) -> None:
        torch.manual_seed(0)
        model = CausalTransformer(_tiny_config())
        ids = torch.randint(0, 512, (2, 16))
        h1 = model.hidden_states(ids)
        h2 = model(ids, return_hidden=True)
        self.assertTrue(torch.allclose(h1, h2, atol=1e-6))
        with self.assertRaises(ValueError):
            model(ids, use_cache=True, return_hidden=True)
        with self.assertRaises(ValueError):
            model(ids, logits_to_keep=4, return_hidden=True)

    def test_setup_distributed_single_process(self) -> None:
        with mock.patch.dict(os.environ, {"WORLD_SIZE": "1"}, clear=False):
            ctx = _setup_distributed("cpu")
        self.assertFalse(ctx.enabled)
        self.assertEqual(ctx.rank, 0)
        self.assertEqual(ctx.world_size, 1)
        self.assertTrue(ctx.is_main)

    def _assert_ddp_grad_parity(self, use_fused_ce: bool, grad_accum: int) -> None:
        torch.manual_seed(99)
        inputs = torch.randint(0, 512, (4, 16), dtype=torch.int64)
        targets = torch.randint(0, 512, (4, 16), dtype=torch.int64)

        torch.manual_seed(123)
        ref_model = CausalTransformer(_tiny_config())
        ref_model.zero_grad(set_to_none=True)
        if use_fused_ce:
            hidden = ref_model.hidden_states(inputs)
            logits = F.linear(
                hidden.reshape(-1, hidden.shape[-1]),
                ref_model.token_embedding.weight,
            )
            loss = F.cross_entropy(logits.float(), targets.reshape(-1))
        else:
            logits = ref_model(inputs)
            loss = chunked_cross_entropy(logits, targets)
        loss.backward()
        ref_grads = {
            name: param.grad.detach().clone()
            for name, param in ref_model.named_parameters()
        }

        with tempfile.TemporaryDirectory() as tmp:
            init_file = Path(tmp) / "rdzv"
            out_file = Path(tmp) / "ddp_grads.pt"
            ctx = mp.get_context("spawn")
            procs = []
            for rank in range(2):
                proc = ctx.Process(
                    target=_worker_grad_parity,
                    args=(
                        rank,
                        2,
                        init_file.as_uri(),
                        inputs.numpy().tobytes(),
                        targets.numpy().tobytes(),
                        use_fused_ce,
                        grad_accum,
                        str(out_file),
                    ),
                )
                proc.start()
                procs.append(proc)
            for proc in procs:
                proc.join(timeout=120)
                if proc.is_alive():
                    proc.terminate()
                    self.fail(f"DDP parity worker timed out (pid={proc.pid})")
                self.assertEqual(proc.exitcode, 0)
            ddp_grads = torch.load(out_file, weights_only=True)
            for name, ref in ref_grads.items():
                self.assertIn(name, ddp_grads)
                self.assertTrue(
                    torch.allclose(ref, ddp_grads[name], atol=1e-5, rtol=1e-4),
                    f"gradient mismatch for {name}: max_diff={(ref - ddp_grads[name]).abs().max()}",
                )

    def test_ddp_grad_parity_standard_and_fused_ce(self) -> None:
        self._assert_ddp_grad_parity(use_fused_ce=False, grad_accum=1)
        self._assert_ddp_grad_parity(use_fused_ce=True, grad_accum=1)
        self._assert_ddp_grad_parity(use_fused_ce=True, grad_accum=2)

    def _run_spawned_train(
        self, kwargs: dict, world_size: int = 2, use_fake_liger: bool = False
    ) -> list[tuple[int, str, str]]:
        with tempfile.TemporaryDirectory() as rdzv_tmp:
            init_file = Path(rdzv_tmp) / "rdzv"
            ctx = mp.get_context("spawn")
            err_queue = ctx.Queue()
            procs = []
            for rank in range(world_size):
                proc = ctx.Process(
                    target=_worker_train,
                    args=(
                        rank,
                        world_size,
                        init_file.as_uri(),
                        kwargs,
                        use_fake_liger,
                        err_queue,
                    ),
                )
                proc.start()
                procs.append(proc)
            for proc in procs:
                proc.join(timeout=120)
                if proc.is_alive():
                    proc.terminate()
                    self.fail(f"DDP worker timed out (pid={proc.pid})")
            errors = []
            while not err_queue.empty():
                errors.append(err_queue.get())
            return errors

    def test_single_gpu_to_ddp_seamless_resume_and_clean_keys(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_dir = _make_dataset(root, shard_count=4)
            output = root / "model.pt"
            base = dict(
                data_dir=data_dir,
                output=output,
                model_config_override=_tiny_config(),
                warmup_steps=1,
                eval_interval=2,
                eval_batches=1,
                checkpoint_interval=2,
                log_interval=1,
                device="cpu",
                precision="fp32",
            )
            train(TrainSettings(**base, steps=2, batch_size=4))
            ckpt1 = torch.load(output, weights_only=True)
            self.assertEqual(ckpt1["step"], 2)
            self.assertEqual(ckpt1["tokens_processed"], 2 * 4 * 16)

            resume_metrics = root / "ddp_resume.metrics.jsonl"
            errors = self._run_spawned_train(
                {
                    **base,
                    "steps": 4,
                    "batch_size": 2,
                    "resume": output,
                    "metrics_path": resume_metrics,
                    "fused_ce": True,
                },
                world_size=2,
                use_fake_liger=True,
            )
            self.assertEqual(errors, [])
            ckpt2 = torch.load(output, weights_only=True)
            self.assertEqual(ckpt2["step"], 4)
            self.assertEqual(ckpt2["tokens_processed"], 4 * 4 * 16)
            self.assertEqual(ckpt2["train_settings"]["world_size"], 2)
            self.assertEqual(ckpt2["train_settings"]["global_batch_size"], 4)
            self.assertEqual(len(ckpt2["batcher_rng_states_by_rank"]), 2)
            self.assertFalse(
                any(
                    key.startswith("module.") or key.startswith("_orig_mod.")
                    for key in ckpt2["model"]
                )
            )
            records = [
                json.loads(line) for line in resume_metrics.read_text().splitlines()
            ]
            self.assertEqual(records[0]["world_size"], 2)
            self.assertEqual(records[0]["global_batch_size"], 4)

            # Second resume with matching world_size restores per-rank batcher RNG states.
            errors2 = self._run_spawned_train(
                {
                    **base,
                    "steps": 5,
                    "batch_size": 2,
                    "resume": output,
                    "metrics_path": root / "ddp_resume2.metrics.jsonl",
                },
                world_size=2,
            )
            self.assertEqual(errors2, [])
            ckpt3 = torch.load(output, weights_only=True)
            self.assertEqual(ckpt3["step"], 5)
            self.assertEqual(ckpt3["tokens_processed"], 5 * 4 * 16)

    def test_resume_batch_change_requires_explicit_flag(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_dir = _make_dataset(root, shard_count=4)
            output = root / "model.pt"
            base = dict(
                data_dir=data_dir,
                output=output,
                model_config_override=_tiny_config(),
                warmup_steps=1,
                eval_interval=0,
                checkpoint_interval=2,
                log_interval=1,
                device="cpu",
                precision="fp32",
            )
            train(TrainSettings(**base, steps=2, batch_size=2))

            errors = self._run_spawned_train(
                {
                    **base,
                    "steps": 3,
                    "batch_size": 2,
                    "resume": output,
                    "metrics_path": root / "fail.metrics.jsonl",
                },
                world_size=2,
            )
            self.assertTrue(errors)
            self.assertTrue(all(err[1] == "ValueError" for err in errors))

            ok_metrics = root / "override.metrics.jsonl"
            errors_ok = self._run_spawned_train(
                {
                    **base,
                    "steps": 3,
                    "batch_size": 2,
                    "learning_rate": 5e-4,
                    "resume": output,
                    "resume_allow_batch_change": True,
                    "metrics_path": ok_metrics,
                },
                world_size=2,
            )
            self.assertEqual(errors_ok, [])
            records = [json.loads(line) for line in ok_metrics.read_text().splitlines()]
            events = [r["event"] for r in records]
            self.assertIn("resume_override", events)
            override = next(r for r in records if r["event"] == "resume_override")
            self.assertEqual(override["overrides"]["global_batch_size"], {"old": 2, "new": 4})
            self.assertEqual(override["overrides"]["learning_rate"]["new"], 5e-4)

    def test_two_shard_merged_dataset_requires_validation_data(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            merged_dir = root / "merged"
            val_dir = root / "val"
            rng = np.random.default_rng(1)
            for lang in ("en", "tr"):
                tokens: list[int] = []
                for _ in range(4):
                    tokens += [256, *rng.integers(260, 512, size=40).tolist(), 257]
                _write_btok(merged_dir / lang / "shard_00000.btok", tokens)
            val_tokens: list[int] = []
            for _ in range(4):
                val_tokens += [256, *rng.integers(260, 512, size=40).tolist(), 257]
            _write_btok(val_dir / "shard_00000.btok", val_tokens)

            output = root / "merged.pt"
            base = dict(
                data_dir=merged_dir,
                output=output,
                steps=2,
                model_config_override=_tiny_config(),
                batch_size=2,
                warmup_steps=1,
                eval_interval=2,
                eval_batches=1,
                checkpoint_interval=2,
                log_interval=1,
                device="cpu",
                precision="fp32",
            )
            with self.assertRaises(ValueError):
                train(TrainSettings(**base))

            train(TrainSettings(**base, validation_data_dir=val_dir))
            self.assertTrue(output.exists())
            records = [
                json.loads(line)
                for line in output.with_suffix(".metrics.jsonl").read_text().splitlines()
            ]
            self.assertEqual(records[0]["validation_data_dir"], str(val_dir))
            self.assertIn("validation", [r["event"] for r in records])


if __name__ == "__main__":
    unittest.main()
