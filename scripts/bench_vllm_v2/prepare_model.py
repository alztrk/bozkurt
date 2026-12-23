"""Bozkurt checkpoint'ini vLLM'in Transformers backend'inin okuyacagi HF dizinine cevirir.

Girdi: export_inference.py'nin yazdigi safetensors (metadata'da config JSON).
Cikti: <out>/model.safetensors + config.json + modeling/configuration dosyalari.

Agirliklar DEGISTIRILMEZ; yalnizca adlar Bozkurt adlarindan standart HF/Llama
adlarina eslenir (qkv -> q/k/v, gate_up -> gate/up). Gomme olcegi (sqrt(d))
model kodunda (modeling_bozkurt.BozkurtModel) uygulanir, agirliga gomulmez.

Kullanim (WSL vLLM venv veya Windows venv, torch+safetensors gerekir):
    python scripts/bench_vllm_v2/prepare_model.py \
        --checkpoint checkpoints/bench_vllm_v2/bozkurt-50m/model.safetensors \
        --out checkpoints/bench_vllm_v2/bozkurt-50m-hf
"""

import argparse
import json
import shutil
from pathlib import Path

from safetensors.torch import load_file, save_file

HF_MODEL_DIR = Path(__file__).resolve().parent / "hf_model"

# Bu bayraklar Llama-esdeger mimariyi bozar; donusturucu bunlari reddeder.
LLAMA_EQUIVALENT_DEFAULTS = {
    "latent_kv_dim": None,
    "sgf_wells": 0,
    "attention_window_size": None,
    "qk_norm": False,
    "gated_attention": False,
    "sandwich_norm": False,
    "subln": False,
    "ternary_weights": False,
    "loop_count": 1,
    "mtp_depth": 0,
    "nope_layer_interval": None,
    "rope_fraction": 1.0,
    "final_logit_softcap": None,
    "rope_scaling": "none",
}


def validate_config(config: dict) -> None:
    problems = []
    for key, expected in LLAMA_EQUIVALENT_DEFAULTS.items():
        actual = config.get(key)
        if actual != expected:
            problems.append(f"{key}={actual!r} (beklenen {expected!r})")
    if config.get("embedding_scale") not in ("sqrt_d", "none"):
        problems.append(
            f"embedding_scale={config.get('embedding_scale')!r} "
            "(donusturucu 'sqrt_d' veya 'none' destekler)"
        )
    if config.get("n_kv_heads") not in (None, config.get("n_heads")):
        problems.append(
            f"n_kv_heads={config.get('n_kv_heads')!r} GQA'dir; "
            "donusturucu MHA varsayar (genisletme gerekir)"
        )
    if problems:
        raise SystemExit(
            "Checkpoint Llama-esdeger mimariden sapiyor, donusturucu genisletilmeli:\n  "
            + "\n  ".join(problems)
        )


def convert_weights(weights: dict[str, "object"]) -> dict[str, "object"]:
    out: dict[str, object] = {"model.embed_tokens.weight": weights["token_embedding.weight"]}
    layers = sorted(
        {int(key.split(".")[1]) for key in weights if key.startswith("blocks.")}
    )
    for index in layers:
        src = f"blocks.{index}."
        dst = f"model.layers.{index}."
        out[dst + "input_layernorm.weight"] = weights[src + "attention_norm.weight"]
        out[dst + "post_attention_layernorm.weight"] = weights[src + "feed_forward_norm.weight"]

        qkv = weights[src + "attention.qkv_proj.weight"]
        # validate_config MHA'yi dogrular: q, k, v dilimleri esit boyutta.
        q_size = qkv.shape[0] // 3
        out[dst + "self_attn.q_proj.weight"] = qkv[:q_size]
        out[dst + "self_attn.k_proj.weight"] = qkv[q_size : 2 * q_size]
        out[dst + "self_attn.v_proj.weight"] = qkv[2 * q_size :]
        out[dst + "self_attn.o_proj.weight"] = weights[src + "attention.out_proj.weight"]

        gate_up = weights[src + "feed_forward.gate_up_proj.weight"]
        half = gate_up.shape[0] // 2
        out[dst + "mlp.gate_proj.weight"] = gate_up[:half]
        out[dst + "mlp.up_proj.weight"] = gate_up[half:]
        out[dst + "mlp.down_proj.weight"] = weights[src + "feed_forward.down_proj.weight"]

    out["model.norm.weight"] = weights["final_norm.weight"]
    return out


def build_config(config: dict) -> dict:
    return {
        "architectures": ["BozkurtForCausalLM"],
        "model_type": "bozkurt",
        "auto_map": {
            "AutoConfig": "modeling_bozkurt.BozkurtConfig",
            "AutoModel": "modeling_bozkurt.BozkurtModel",
            "AutoModelForCausalLM": "modeling_bozkurt.BozkurtForCausalLM",
        },
        "embedding_scale": config.get("embedding_scale", "sqrt_d"),
        "hidden_size": config["d_model"],
        "intermediate_size": config["ffn_dim"],
        "num_hidden_layers": config["n_layers"],
        "num_attention_heads": config["n_heads"],
        "num_key_value_heads": config.get("n_kv_heads") or config["n_heads"],
        "head_dim": config["d_model"] // config["n_heads"],
        "max_position_embeddings": config["max_seq_len"],
        "rope_theta": config.get("rope_base", 10000.0),
        "rms_norm_eps": config.get("norm_eps", 1e-5),
        "vocab_size": config["vocab_size"],
        "hidden_act": "silu",
        "attention_bias": False,
        "mlp_bias": False,
        "tie_word_embeddings": True,
        "bos_token_id": 256,
        "eos_token_id": 257,
        "pad_token_id": 258,
        "dtype": "float32",
        "torch_dtype": "float32",
        "use_cache": True,
        # Orijinal checkpoint kimligi (rapor/izlenebilirlik icin)
        "bozkurt_source": config,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--checkpoint", type=Path, required=True,
                        help="export_inference.py ciktisi (.safetensors)")
    parser.add_argument("--out", type=Path, required=True, help="HF model dizini")
    parser.add_argument("--no-validate", action="store_true",
                        help="mimari esdegerlik kontrolunu atla (test amacli)")
    args = parser.parse_args()

    weights = load_file(str(args.checkpoint))
    config = json.loads(load_file_metadata(args.checkpoint)["config"])
    if not args.no_validate:
        validate_config(config)

    converted = convert_weights(weights)
    # 1 gomme + katman basina 9 (2 norm, q/k/v/o, gate/up/down) + 1 final norm
    expected = 2 + 9 * int(config["n_layers"])
    if len(converted) != expected:
        raise SystemExit(f"beklenen {expected} tensör, uretilen {len(converted)}")

    args.out.mkdir(parents=True, exist_ok=True)
    save_file(
        {key: value.contiguous() for key, value in converted.items()},
        str(args.out / "model.safetensors"),
    )
    (args.out / "config.json").write_text(
        json.dumps(build_config(config), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    for name in ("modeling_bozkurt.py",):
        shutil.copy2(HF_MODEL_DIR / name, args.out / name)
    print(f"yazildi: {args.out} ({len(converted)} tensör)")
    return 0


def load_file_metadata(path: Path) -> dict:
    from safetensors import safe_open

    with safe_open(str(path), framework="pt") as handle:
        return handle.metadata() or {}


if __name__ == "__main__":
    raise SystemExit(main())
