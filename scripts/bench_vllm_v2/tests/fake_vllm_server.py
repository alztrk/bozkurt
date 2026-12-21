"""GPU'suz testler icin sahte vLLM OpenAI-uyumlu sunucu (stdlib http.server).

Gercek vLLM'in yanit semasini taklit eder: /v1/models, /version, /metrics ve
/v1/completions (prompt_logprobs + token_ids + usage). Hata enjeksiyonu ve
sayac artisi desteklenir; boylece istemci yeniden deneme, puanlama ve uctan
uca smoke testleri CPU'da kosulabilir.
"""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


def fake_logprob(token: int, position: int) -> float:
    """Sahte modelin log-olasiligi: token ve konuma gore deterministik."""
    return -0.5 - ((token * 7 + position) % 5) * 0.05


class FakeConfig:
    def __init__(self) -> None:
        self.fail_next = 0
        self.fail_status = 503
        self.always_fail = False
        self.requests = 0
        self.include_eos = False
        self.omit_last_token_entry = False
        self.metric_prompt_tokens = 1000.0
        self.metric_generation_tokens = 50.0
        self.metric_requests = 3.0


class FakeVLLMServer:
    def __init__(self) -> None:
        self.config = FakeConfig()
        self._httpd = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self._httpd.config = self.config
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)

    def __enter__(self) -> "FakeVLLMServer":
        self._thread.start()
        return self

    def __exit__(self, *exc_info) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()
        self._thread.join(timeout=5)

    @property
    def url(self) -> str:
        host, port = self._httpd.server_address[:2]
        return f"http://{host}:{port}"


class _Handler(BaseHTTPRequestHandler):
    def log_message(self, *args) -> None:  # sessiz test
        pass

    def _send(self, code: int, body: str, content_type: str = "application/json") -> None:
        data = body.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:  # noqa: N802 - http.server API
        config = self.server.config
        if self.path == "/v1/models":
            self._send(200, json.dumps({"data": [{"id": "bozkurt-50m",
                                                 "object": "model"}]}))
        elif self.path == "/version":
            self._send(200, json.dumps({"version": "fake-0.0"}))
        elif self.path == "/metrics":
            text = (
                "# HELP vllm:prompt_tokens_total Sahte sayac\n"
                f'vllm:prompt_tokens_total{{model_name="bozkurt-50m"}} '
                f"{config.metric_prompt_tokens}\n"
                f'vllm:generation_tokens_total{{model_name="bozkurt-50m"}} '
                f"{config.metric_generation_tokens}\n"
                f'vllm:request_success_total{{finished_reason="stop",model_name="bozkurt-50m"}} '
                f"{config.metric_requests}\n"
            )
            self._send(200, text, "text/plain")
        else:
            self._send(404, "{}")

    def do_POST(self) -> None:  # noqa: N802 - http.server API
        config = self.server.config
        config.requests += 1
        length = int(self.headers.get("Content-Length", 0))
        payload = json.loads(self.rfile.read(length).decode("utf-8"))
        if config.always_fail or config.fail_next > 0:
            if config.fail_next > 0:
                config.fail_next -= 1
            self._send(config.fail_status, json.dumps({"error": "injected failure"}))
            return
        prompts = payload.get("prompt") or []
        wants_prompt_logprobs = payload.get("prompt_logprobs") is not None
        max_tokens = int(payload.get("max_tokens") or 0)
        choices, prompt_tokens, completion_tokens = [], 0, 0
        for index, ids in enumerate(prompts):
            prompt_tokens += len(ids)
            token_ids = [300 + ((index * 7 + i) % 20) for i in range(max_tokens)]
            if config.include_eos and len(token_ids) >= 2:
                token_ids[1] = 257  # EOS
            completion_tokens += len(token_ids)
            prompt_logprobs = None
            if wants_prompt_logprobs:
                prompt_logprobs = [None]
                for position in range(1, len(ids)):
                    token = ids[position]
                    if (config.omit_last_token_entry
                            and position == len(ids) - 1):
                        prompt_logprobs.append({})
                        continue
                    prompt_logprobs.append({
                        str(token): {"logprob": fake_logprob(token, position),
                                     "rank": 1},
                    })
            choices.append({"index": index, "text": "", "token_ids": token_ids,
                            "prompt_logprobs": prompt_logprobs})
        config.metric_prompt_tokens += prompt_tokens
        config.metric_generation_tokens += completion_tokens
        config.metric_requests += 1
        body = {
            "choices": choices,
            "usage": {"prompt_tokens": prompt_tokens,
                      "completion_tokens": completion_tokens,
                      "total_tokens": prompt_tokens + completion_tokens},
        }
        self._send(200, json.dumps(body))
