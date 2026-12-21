"""vLLM OpenAI-uyumlu istemci (v2): yeniden deneme, zamanlama ve metrik toplama.

Token-id tabanlidir: sozluk istemcide ``bozkurt.dataset.Vocab`` ile uygulanir,
sunucu ``--skip-tokenizer-init`` ile calisir.

- Gecici hatalar (HTTP 408/429/500/502/503/504, baglanti hatasi, zaman asimi)
  ustel geri cekilmeyle yeniden denenir; 4xx (429 disinda) kalici hatadir.
- Her istek icin sure, istem/uretim token sayisi ve deneme sayisi kaydedilir;
  ``throughput_summary`` bunlardan istemci tarafi tok/s uretir.
- ``server_metrics`` / ``parse_prometheus`` ile vLLM'in kendi /metrics
  sayaclarindan sunucu tarafi throughput da alinabilir.
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request

BOS_ID, EOS_ID, PAD_ID = 256, 257, 258

RETRYABLE_STATUS = {408, 429, 500, 502, 503, 504}


class VLLMError(RuntimeError):
    """Sunucudan gelen kalici hata."""


class VLLMClient:
    def __init__(self, base_url: str, model: str, timeout: float = 600.0,
                 max_retries: int = 4, retry_backoff: float = 2.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout
        self.max_retries = max_retries
        self.retry_backoff = retry_backoff
        self.stats: list[dict] = []

    # --- alt seviye -------------------------------------------------------

    def _open(self, path: str, payload: dict | None = None) -> tuple[bytes, dict]:
        url = self.base_url + path
        data = None if payload is None else json.dumps(payload).encode("utf-8")
        headers = {"Content-Type": "application/json"} if data else {}
        attempt, last_error = 0, None
        while attempt <= self.max_retries:
            request = urllib.request.Request(url, data=data, headers=headers)
            try:
                with urllib.request.urlopen(request, timeout=self.timeout) as resp:
                    return resp.read(), {"retries": attempt}
            except urllib.error.HTTPError as error:
                body = error.read().decode("utf-8", errors="replace")
                last_error = VLLMError(f"HTTP {error.code}: {body[:2000]}")
                if error.code not in RETRYABLE_STATUS or attempt == self.max_retries:
                    raise last_error from error
                retry_after = error.headers.get("Retry-After") if error.headers else None
                wait = self._wait_seconds(attempt, retry_after)
            except (urllib.error.URLError, TimeoutError, ConnectionError) as error:
                last_error = VLLMError(f"{type(error).__name__}: {error}")
                if attempt == self.max_retries:
                    raise last_error from error
                wait = self._wait_seconds(attempt, None)
            if wait > 0:
                time.sleep(wait)
            attempt += 1
        raise last_error or VLLMError("bilinmeyen hata")

    def _wait_seconds(self, attempt: int, retry_after: str | None) -> float:
        if retry_after:
            try:
                return min(float(retry_after), 60.0)
            except ValueError:
                pass
        return self.retry_backoff * (2 ** attempt)

    def _get_json(self, path: str) -> dict:
        body, _ = self._open(path)
        return json.loads(body.decode("utf-8"))

    def get_text(self, path: str) -> str:
        body, _ = self._open(path)
        return body.decode("utf-8", errors="replace")

    # --- ust seviye -------------------------------------------------------

    def models(self) -> list[dict]:
        try:
            return self._get_json("/v1/models").get("data", [])
        except Exception:  # noqa: BLE001 - bilgi amacli, kosuyu durdurmaz
            return []

    def ping(self) -> list[dict]:
        """Sunucunun ayakta oldugunu dogrular; hata kalici ise yukseltir."""
        return self._get_json("/v1/models").get("data", [])

    def version(self) -> dict:
        try:
            return self._get_json("/version")
        except Exception:  # noqa: BLE001
            return {}

    def server_metrics(self) -> dict[str, float]:
        """vLLM /metrics sayaclarini (varsa) sozluk olarak dondurur."""
        try:
            return parse_prometheus(self.get_text("/metrics"))
        except Exception:  # noqa: BLE001 - metrics kapali olabilir
            return {}

    def completions(self, prompts: list[list[int]], *, max_tokens: int = 1,
                    prompt_logprobs: int | None = None, logprobs: int | None = None,
                    temperature: float = 0.0,
                    stop_token_ids: tuple[int, ...] = (EOS_ID, PAD_ID),
                    seed: int = 0) -> list[dict]:
        payload = {
            "model": self.model,
            "prompt": prompts,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "stop_token_ids": list(stop_token_ids),
            "return_token_ids": True,
            "seed": seed,
        }
        if prompt_logprobs is not None:
            payload["prompt_logprobs"] = prompt_logprobs
        if logprobs is not None:
            payload["logprobs"] = logprobs
        started = time.perf_counter()
        body, transport = self._open("/v1/completions", payload)
        elapsed = time.perf_counter() - started
        data = json.loads(body.decode("utf-8"))
        if "error" in data:
            raise VLLMError(str(data["error"]))
        usage = data.get("usage") or {}
        self.stats.append({
            "prompts": len(prompts),
            "prompt_tokens": int(usage.get("prompt_tokens", 0)),
            "completion_tokens": int(usage.get("completion_tokens", 0)),
            "seconds": elapsed,
            "retries": int(transport.get("retries", 0)),
            "max_prompt_len": max((len(p) for p in prompts), default=0),
        })
        return sorted(data["choices"], key=lambda choice: choice["index"])

    def score(self, prompts: list[list[int]],
              starts: list[int] | None = None) -> list[dict]:
        """Her istem icin [start, son) araliginin toplam NLL'i ve token sayisi.

        ``first_token_nll``: ilk puanlanan tokenin NLL'i (secenek bazli ek
        metrik icin; ayni yanittan cikarilir, ek istek gerektirmez).
        """
        choices = self.completions(prompts, max_tokens=1, prompt_logprobs=1)
        starts = starts or [1] * len(prompts)
        results = []
        for ids, start, choice in zip(prompts, starts, choices):
            prompt_logprobs = choice.get("prompt_logprobs") or [None] * len(ids)
            total, counted, missing = 0.0, 0, 0
            first_token_nll = None
            for position in range(max(start, 1), len(ids)):
                entry = prompt_logprobs[position]
                token_entry = entry.get(str(ids[position])) if entry else None
                if token_entry is None:
                    missing += 1
                    continue
                nll = -float(token_entry["logprob"])
                if position == start and first_token_nll is None:
                    first_token_nll = nll
                total += nll
                counted += 1
            results.append({"nll": total, "tokens": counted, "missing": missing,
                            "first_token_nll": first_token_nll})
        return results

    def generate(self, prompts: list[list[int]], max_tokens: int) -> list[list[int]]:
        choices = self.completions(prompts, max_tokens=max_tokens)
        generated = []
        for choice in choices:
            ids = list(choice.get("token_ids") or [])
            for index, token in enumerate(ids):
                if token in (EOS_ID, PAD_ID):
                    ids = ids[:index]
                    break
            generated.append(ids)
        return generated

    def throughput(self) -> dict:
        from scoring import throughput_summary

        return throughput_summary(self.stats)


def parse_prometheus(text: str) -> dict[str, float]:
    """Prometheus metnini {metrik_adi: toplam} sozlugune cevirir (etiketler birlesir)."""
    values: dict[str, float] = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        name, _, value = line.rpartition(" ")
        if not name or not value:
            continue
        base = name.split("{", 1)[0]
        try:
            number = float(value)
        except ValueError:
            continue
        values[base] = values.get(base, 0.0) + number
    return values


def metrics_delta(before: dict[str, float], after: dict[str, float]) -> dict[str, float]:
    return {key: round(after[key] - before.get(key, 0.0), 4)
            for key in after if key in before or before == {}}


def server_throughput(before: dict[str, float], after: dict[str, float],
                      seconds: float) -> dict:
    """vLLM sayac farklarindan sunucu tarafi throughput."""
    delta = {key: after[key] - before.get(key, 0.0)
             for key in after if key in before}
    prompt = delta.get("vllm:prompt_tokens_total")
    generation = delta.get("vllm:generation_tokens_total")
    result = {
        "metrics_available": bool(delta),
        "seconds": round(seconds, 3),
        "prompt_tokens": None if prompt is None else round(prompt, 1),
        "generation_tokens": None if generation is None else round(generation, 1),
        "prompt_tokens_per_s": None,
        "generation_tokens_per_s": None,
        "delta_subset": {key: round(value, 2) for key, value in delta.items()
                         if key in ("vllm:prompt_tokens_total",
                                    "vllm:generation_tokens_total",
                                    "vllm:request_success_total")},
    }
    if seconds > 0 and prompt is not None:
        result["prompt_tokens_per_s"] = round(prompt / seconds, 2)
    if seconds > 0 and generation is not None:
        result["generation_tokens_per_s"] = round(generation / seconds, 2)
    return result
