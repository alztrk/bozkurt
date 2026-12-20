"""GPU benchmark protokolu testleri: plan, muhasebe, hiz ve CPU duman kosusu.

Duman testi minik modelle 2 adim kosar (tam pilot degil); tum kollar kurulur
ve en az bir adim atar. GPU gerekmez.
"""

from __future__ import annotations

import json
import struct
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

import gpu_bench_protocol as protocol  # noqa: E402
from bozkurt.dataset import Vocab, fingerprint_of_vocab  # noqa: E402
from bozkurt.train import parse_seq_schedule  # noqa: E402

ALL_ARMS = tuple(protocol.ARM_SCHEDULES)


# --------------------------------------------------------------------------- #
# Yardimcilar: sentetik BTID veri + BVOC sozluk (repo verisine bagimli degil)
# --------------------------------------------------------------------------- #
def write_btok(
    path: Path, tokens: list[int], vocab_size: int = 512, fingerprint: int = 7
) -> None:
    header = struct.pack("<4sHHIQ", b"BTID", 2, 0, vocab_size, fingerprint)
    path.write_bytes(header + np.asarray(tokens, dtype="<u2").tobytes())


def write_vocab(path: Path, entries: list[bytes]) -> Path:
    payload = b"BVOC" + struct.pack("<I", len(entries))
    payload += b"".join(bytes([len(entry)]) + entry for entry in entries)
    path.write_bytes(payload)
    return path


def make_dataset(
    root: Path,
    shards_per_lang: int = 3,
    docs: int = 20,
    doc_len: int = 300,
    fingerprint: int = 7,
) -> Path:
    """en/tr general altinda kucuk shard'lar; her shard > 2048 token."""
    rng = np.random.default_rng(0)
    for language in ("en", "tr"):
        directory = root / language / "general"
        directory.mkdir(parents=True, exist_ok=True)
        for shard_index in range(shards_per_lang):
            tokens: list[int] = []
            for _ in range(docs):
                document = rng.integers(260, 512, size=doc_len).tolist()
                tokens += [256, *document, 257]
            write_btok(
                directory / f"shard_{shard_index:05d}.btok", tokens,
                fingerprint=fingerprint)
    return root


def smoke_args(tmp_path: Path, *overrides: str):
    vocab_path = write_vocab(
        tmp_path / "tiny.vocab", [bytes([index]) for index in range(252)])
    fingerprint = fingerprint_of_vocab(vocab_path)
    data = make_dataset(tmp_path / "data", fingerprint=fingerprint)
    argv = [
        "--data-dir", str(data), "--dev-validation",
        "--vocab", str(vocab_path),
        "--arms", "A,B,C,D,E,F", "--seeds", "17",
        "--token-budget", "4096", "--batch-tokens", "2048", "--grad-accum", "2",
        "--device", "cpu", "--precision", "fp32", "--threads", "3",
        "--d-model", "32", "--n-layers", "2", "--n-heads", "4", "--ffn-dim", "64",
        "--seq-eval-lengths", "512", "--eval-batches", "1", "--eval-every", "0",
        "--warmup-steps", "1", "--train-shards-per-lang", "1",
        "--dev-shards-per-lang", "1", "--output-dir", str(tmp_path / "out"),
        *overrides,
    ]
    return protocol.parse_args(argv)


# --------------------------------------------------------------------------- #
# Plan: esit token, esit optimizer adimi, esit effective batch
# --------------------------------------------------------------------------- #
def test_arm_schedules_cover_required_plans() -> None:
    assert set(protocol.ARM_SCHEDULES) == set("ABCDEF")
    expected = {
        "A": [512], "B": [1024], "C": [2048],
        "D": [512, 1024, 2048], "E": [256, 512, 1024, 2048], "F": [512, 2048],
    }
    for arm, text in protocol.ARM_SCHEDULES.items():
        schedule = parse_seq_schedule(text)
        assert [seq for seq, _ in schedule] == expected[arm]
        assert abs(sum(fraction for _, fraction in schedule) - 1.0) < 1e-9


@pytest.mark.parametrize("batch_tokens", protocol.BATCH_TOKEN_CANDIDATES)
@pytest.mark.parametrize("total_steps", (1, 2, 3, 10, 257))
def test_all_arms_keep_equal_tokens_and_effective_batch(
    batch_tokens: int, total_steps: int
) -> None:
    for arm in ALL_ARMS:
        phases = protocol.plan_arm(arm, total_steps, batch_tokens, grad_accum=2)
        assert sum(phase.steps for phase in phases) == total_steps
        assert sum(phase.tokens for phase in phases) == total_steps * batch_tokens
        assert phases[0].start_step == 1
        assert phases[-1].end_step == total_steps
        for phase in phases:
            # Effective batch her fazda ayni: mikro x seq x birikim = batch_tokens.
            assert phase.micro_batch * phase.seq_len * phase.grad_accum == batch_tokens
            assert 1 <= phase.grad_accum <= 2
        for previous, following in zip(phases, phases[1:]):
            assert following.start_step == previous.end_step + 1


def test_allocate_steps_always_sums_to_total() -> None:
    fractions = [fraction for _, fraction in parse_seq_schedule(protocol.ARM_SCHEDULES["E"])]
    for total in (1, 2, 3, 4, 5, 10, 257):
        counts = protocol.allocate_steps(total, fractions)
        assert sum(counts) == total
        assert all(count >= 0 for count in counts)
        if total >= len(fractions):
            assert all(count >= 1 for count in counts)


def test_grad_accum_shrinks_when_sequence_is_long() -> None:
    grad, micro = protocol.micro_shape(2048, 2048, 4)
    assert (grad, micro) == (1, 1)  # 2 birikim x 2048 token'a sigmaz
    grad, micro = protocol.micro_shape(512, 2048, 4)
    assert (grad, micro) == (4, 1)
    grad, micro = protocol.micro_shape(512, 4096, 2)
    assert (grad, micro) == (2, 4)
    with pytest.raises(ValueError):
        protocol.micro_shape(768, 2048, 2)  # tam bolunmuyor: esitlik garantisi yok


def test_plan_steps_truncates_with_remainder() -> None:
    assert protocol.plan_steps(10_000, 4096) == (2, 8192, 1808)
    assert protocol.plan_steps(4096, 4096) == (1, 4096, 0)
    with pytest.raises(ValueError):
        protocol.plan_steps(1024, 4096)


# --------------------------------------------------------------------------- #
# Token muhasebesi: padding, hash kaydi, tekrar tespiti
# --------------------------------------------------------------------------- #
def test_real_token_count_excludes_padding() -> None:
    pad = 258
    inputs = torch.tensor([[1, pad, 3, pad], [4, 5, pad, 7]])
    assert protocol.count_real_tokens(inputs) == 8
    assert protocol.count_real_tokens(inputs, pad) == 5


def test_batch_digest_is_deterministic_and_sensitive() -> None:
    batch = torch.arange(12).reshape(3, 4)
    targets = batch + 1
    first = protocol.batch_digest(batch, targets)
    assert first == protocol.batch_digest(batch.clone(), targets.clone())
    changed = batch.clone()
    changed[0, 0] = 999
    assert protocol.batch_digest(changed, targets) != first


def test_accounting_records_phases_and_detects_repeats() -> None:
    phases = protocol.plan_arm("D", 4, 2048, grad_accum=2)
    accounting = protocol.TokenAccounting(phases)
    batch = torch.arange(2 * 512).reshape(2, 512)
    first = accounting.record(0, 1, 0, batch, batch)
    second = accounting.record(0, 1, 1, batch + 1000, batch + 1000)
    repeated = accounting.record(0, 1, 2, batch, batch)  # ayni batch yeniden
    assert first["hash"] == repeated["hash"]
    assert second["hash"] != first["hash"]
    assert accounting.duplicate_batches == 1
    assert accounting.phases[0].micro_batches == 3
    assert accounting.phases[0].unique_batches == 2
    assert accounting.phases[0].first_batch == first
    assert accounting.phases[0].last_batch == repeated
    assert accounting.total_real_tokens == 3 * batch.numel()
    assert accounting.total_padding_tokens == 0
    # Plan D 4 adim x 2048 = 8192 token bekler; bu ornek eksik kaldi.
    assert accounting.summary()["match"] is False


def test_accounting_total_matches_planned_budget() -> None:
    phases = protocol.plan_arm("D", 3, 2048, grad_accum=2)
    accounting = protocol.TokenAccounting(phases)
    counter = 0
    for phase in phases:
        for micro in range(phase.steps * phase.grad_accum):
            batch = torch.full((phase.micro_batch, phase.seq_len), counter)
            accounting.record(phase.index, 1, micro, batch, batch)
            counter += 1
    summary = accounting.summary()
    assert summary["match"] is True
    assert summary["phase_match"] is True
    assert summary["planned_tokens"] == 3 * 2048
    assert summary["processed_tokens"] == 3 * 2048
    assert summary["duplicate_batches"] == 0


# --------------------------------------------------------------------------- #
# Sure ve hiz metrikleri
# --------------------------------------------------------------------------- #
def test_timing_breakdown_is_additive() -> None:
    timing = protocol.Timing(
        setup_s=1.0, step_s=2.0, forward_s=0.5, backward_s=1.0,
        optimizer_s=0.25, data_wait_s=0.1, step_other_s=0.15,
        validation_s=0.5, rebuild_s=0.2, checkpoint_s=0.1, warmup_s=0.3,
    )
    total = 1.0 + 2.0 + 0.5 + 0.2 + 0.1
    rows = timing.breakdown(total)
    assert rows[-1]["label"] == "TOPLAM"
    assert rows[-1]["seconds"] == pytest.approx(total)
    warmup = next(row for row in rows if "warmup" in row["label"])
    assert warmup["subset"] is True
    assert any(row["label"] == "Hesaba katilmayan" for row in rows)


def test_pilot_weighted_average_overestimates_honest_rate() -> None:
    # Esit tokenli iki aralik: biri 10x daha uzun. Pilot metriği aritmetik
    # ortalama oldugu icin durust toplam orandan buyuk cikar (AM >= HM).
    records = [
        {"event": "train", "tokens_processed": 100, "tokens_per_second": 100.0},
        {"event": "train", "tokens_processed": 200, "tokens_per_second": 10.0},
    ]
    pilot = protocol._weighted_tokens_per_second(records)
    honest = 200 / 11
    assert pilot > honest
    equal = [
        {"event": "train", "tokens_processed": 100, "tokens_per_second": 50.0},
        {"event": "train", "tokens_processed": 200, "tokens_per_second": 50.0},
    ]
    assert protocol._weighted_tokens_per_second(equal) == pytest.approx(50.0)


def test_token_byte_lengths() -> None:
    vocab = Vocab([b"ab", b"c"])
    lengths = protocol.token_byte_lengths(vocab)
    assert lengths[65] == 1          # ham bayt tokeni 'A'
    assert lengths[260] == 2         # ogrenilmis 'ab'
    assert lengths[261] == 1         # ogrenilmis 'c'
    assert lengths[256] == 0         # BOS


# --------------------------------------------------------------------------- #
# Veri secimi: dev dilimi data-dir icinden, holdout yasak
# --------------------------------------------------------------------------- #
def test_select_train_dev_paths_is_disjoint_and_inside_data_dir(tmp_path: Path) -> None:
    data = make_dataset(tmp_path / "data", shards_per_lang=3)
    train, dev = protocol.select_train_dev_paths(
        data, "*/general/*.btok", train_per_language=1, dev_per_language=1)
    assert len(train) == 2
    assert set(dev) == {"en", "tr"}
    all_paths = train + [path for paths in dev.values() for path in paths]
    assert all(path.is_relative_to(data) for path in all_paths)
    assert len(set(all_paths)) == len(all_paths)  # egitim/dev cakismaz
    assert not any("holdout" in path.parts for path in all_paths)


def test_select_train_dev_paths_rejects_holdout(tmp_path: Path) -> None:
    data = make_dataset(tmp_path / "data", shards_per_lang=1)
    holdout = data / "holdout" / "general"
    holdout.mkdir(parents=True)
    write_btok(holdout / "shard_00000.btok", list(range(4000)))
    with pytest.raises(ValueError, match="holdout"):
        protocol.select_train_dev_paths(
            data, "*/general/*.btok", train_per_language=1, dev_per_language=0)


# --------------------------------------------------------------------------- #
# Optimizer etiketi + komut matrisi
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("label", protocol.OPTIMIZER_LABELS)
def test_optimizer_labels_are_carried(label: str) -> None:
    args = protocol.parse_args(["--device", "cpu", "--optimizer", label])
    assert args.optimizer == label


def test_command_matrix_covers_all_stages() -> None:
    args = protocol.parse_args(
        ["--device", "cpu", "--matrix-top-arms", "D,F"])
    entries = protocol.build_command_matrix(args)
    stages = {entry["stage"] for entry in entries}
    assert {
        "P0-50m-eleme", "P0-50m-finalist", "P0-150m",
        "P2-batch", "P3-optimizer",
    } <= stages
    assert {entry["arm"] for entry in entries
            if entry["stage"] == "P0-50m-eleme"} == set("ABCDEF")
    assert {entry["batch_tokens"] for entry in entries
            if entry["stage"] == "P2-batch"} == set(protocol.BATCH_TOKEN_CANDIDATES)
    assert {entry["optimizer"] for entry in entries
            if entry["stage"] == "P3-optimizer"} == set(protocol.OPTIMIZER_LABELS)
    assert len([entry for entry in entries if entry["stage"] == "P0-50m-finalist"]) == 6
    assert len([entry for entry in entries if entry["stage"] == "P0-150m"]) == 6
    markdown = protocol.render_matrix_markdown(entries)
    assert "GPU Komut Matrisi" in markdown
    assert "P3-optimizer" in markdown


# --------------------------------------------------------------------------- #
# CPU duman testi: minik model, 2 adim, tum kollar
# --------------------------------------------------------------------------- #
def test_cpu_smoke_runs_every_arm_two_steps(tmp_path: Path) -> None:
    args = smoke_args(tmp_path)
    results = protocol.run_protocol(args)
    assert len(results) == 6
    for result in results:
        label = result["label"]
        assert label["arm"] in ALL_ARMS
        assert label["batch_tokens"] == 2048
        assert label["optimizer"] == "adamw_wsd"
        assert label["seq_plan"] == protocol.ARM_SCHEDULES[label["arm"]]
        assert result["budget"]["steps"] == 2
        assert result["budget"]["planned_tokens"] == 4096
        accounting = result["accounting"]
        assert accounting["match"] is True
        assert accounting["phase_match"] is True
        assert accounting["processed_tokens"] == 4096
        assert accounting["padding_tokens"] == 0
        assert sum(phase["processed_tokens"] for phase in result["phases"]) == 4096
        assert result["timing"]["total_s"] > 0
        assert result["speed"]["total_tokens_per_second"] > 0
        assert result["timing"]["breakdown"][-1]["label"] == "TOPLAM"
        validation = result["validation"]
        assert validation["dev_validation"] is True
        assert set(validation["final"]) == {"en", "tr"}
        for cells in validation["final"].values():
            assert set(cells) == {512}
            assert cells[512]["loss"] > 0
            assert cells[512]["bpb"] > 0
    json_path = tmp_path / "out" / "results.json"
    markdown_path = tmp_path / "out" / "summary.md"
    assert json_path.exists() and markdown_path.exists()
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert len(payload["runs"]) == 6
    assert payload["meta"]["dev_validation"] is True
    markdown = markdown_path.read_text(encoding="utf-8")
    assert "## Ozet" in markdown
    assert "pilot-AM tok/s" in markdown
    assert "armA_seed17_bt2048_adamw_wsd" in markdown


def test_phase_transition_accounting_with_real_run(tmp_path: Path) -> None:
    args = smoke_args(
        tmp_path, "--arms", "D", "--token-budget", "10240",
        "--warmup-steps", "0", "--seq-eval-lengths", "512",
    )
    results = protocol.run_protocol(args)
    result = results[0]
    assert [phase["seq_len"] for phase in result["phases"]] == [512, 1024, 2048]
    assert [phase["steps"] for phase in result["phases"]] == [3, 1, 1]
    for phase in result["phases"]:
        assert phase["processed_tokens"] == phase["planned_tokens"]
        assert phase["processed_tokens"] == phase["steps"] * 2048
        assert phase["first_batch"] is not None
        assert phase["last_batch"] is not None
    first_hashes = [phase["first_batch"]["hash"] for phase in result["phases"]]
    last_hashes = [phase["last_batch"]["hash"] for phase in result["phases"]]
    assert len(set(first_hashes)) == len(first_hashes)
    assert first_hashes[0] != last_hashes[0]
    assert result["accounting"]["duplicate_batches"] == 0
    transitions = [event for event in result["events"] if event["event"] == "seq_phase"]
    assert [event["seq_len"] for event in transitions] == [512, 1024, 2048]
    assert result["timing"]["rebuild_s"] > 0


def test_padding_violation_fails_loudly(tmp_path: Path) -> None:
    # BOS kimligi padding sayilirsa gercek token butcesi tutmaz; harness durur.
    args = smoke_args(
        tmp_path, "--arms", "A", "--token-budget", "2048",
        "--pad-token-id", "256",
    )
    with pytest.raises(RuntimeError, match="token muhasebesi"):
        protocol.run_protocol(args)


# --------------------------------------------------------------------------- #
# P3 optimizer baglama: gercek siniflar, Schedule-Free eval agirliklari
# --------------------------------------------------------------------------- #
def test_build_optimizer_maps_labels() -> None:
    from bozkurt.optimizer import SCALE, ScheduleFreeAdamW, ScheduleFreePlus

    model = torch.nn.Sequential(torch.nn.Linear(8, 8))
    expected = {
        "adamw_wsd": torch.optim.AdamW,
        "schedule_free": ScheduleFreeAdamW,
        "schedule_free_plus": ScheduleFreePlus,
        "scale": SCALE,
    }
    for label, cls in expected.items():
        optimizer = protocol.build_optimizer(label, model, 1e-3, 0.01)
        assert isinstance(optimizer, cls), label


def test_schedule_free_validation_uses_eval_weights(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Madde 10: validasyon x (eval) agirliklariyla, adimlar y agirliklariyla."""
    from bozkurt.optimizer import ScheduleFreeAdamW

    calls: list[str] = []
    captured: list[ScheduleFreeAdamW] = []
    orig_eval = ScheduleFreeAdamW.eval
    orig_train = ScheduleFreeAdamW.train
    orig_validate = protocol.evaluate_development

    def rec_eval(self):
        calls.append("eval")
        captured.append(self)
        return orig_eval(self)

    def rec_train(self):
        calls.append("train")
        return orig_train(self)

    def rec_validate(*args, **kwargs):
        # Validasyon aninda optimizer eval modunda olmali (p = x).
        assert captured, "validasyondan once eval() cagrilmadi"
        assert all(not group["train_mode"] for group in captured[-1].param_groups)
        calls.append("validate")
        return orig_validate(*args, **kwargs)

    monkeypatch.setattr(ScheduleFreeAdamW, "eval", rec_eval)
    monkeypatch.setattr(ScheduleFreeAdamW, "train", rec_train)
    monkeypatch.setattr(protocol, "evaluate_development", rec_validate)

    args = smoke_args(
        tmp_path, "--arms", "A", "--optimizer", "schedule_free",
        "--eval-every", "2", "--checkpoint-every", "0",
    )
    protocol.run_protocol(args)

    # Ilk cagri train (baslangic); her validasyon eval -> validate -> train.
    assert calls[0] == "train"
    assert "validate" in calls
    for index, call in enumerate(calls):
        if call == "validate":
            assert calls[index - 1] == "eval"
            assert calls[index + 1] == "train"


def test_schedule_free_ignores_external_lr_schedule(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from bozkurt.optimizer import ScheduleFreeAdamW

    seen: list[float] = []
    orig_step = ScheduleFreeAdamW.step

    def rec_step(self, closure=None):
        seen.append(self.param_groups[0]["lr"])
        return orig_step(self, closure)

    monkeypatch.setattr(ScheduleFreeAdamW, "step", rec_step)
    args = smoke_args(
        tmp_path, "--arms", "A", "--optimizer", "schedule_free",
        "--lr-schedule", "wsd", "--token-budget", "4096",
    )
    protocol.run_protocol(args)
    assert seen
    # Harici WSD zamanlamasi Schedule-Free'a uygulanmaz: LR sabit kalir.
    assert all(lr == pytest.approx(args.learning_rate) for lr in seen)
