"""vLLM istemcisinin sahte sunucuyla testleri: yeniden deneme, puanlama, metrik."""

import unittest

import v2path  # noqa: F401 - sys.path kurulumu
from client import (VLLMClient, VLLMError, metrics_delta, parse_prometheus,
                    server_throughput)
from fake_vllm_server import FakeVLLMServer, fake_logprob


class ClientTests(unittest.TestCase):
    def make_client(self, server) -> VLLMClient:
        return VLLMClient(server.url, "bozkurt-50m", timeout=10,
                          max_retries=2, retry_backoff=0.0)

    def test_models_and_version(self):
        with FakeVLLMServer() as server:
            client = self.make_client(server)
            self.assertEqual(client.ping()[0]["id"], "bozkurt-50m")
            self.assertEqual(client.version()["version"], "fake-0.0")

    def test_completions_usage_and_stats(self):
        with FakeVLLMServer() as server:
            client = self.make_client(server)
            choices = client.completions([[256, 300, 301], [256, 302]], max_tokens=1)
            self.assertEqual([c["index"] for c in choices], [0, 1])
            self.assertEqual(len(client.stats), 1)
            self.assertEqual(client.stats[0]["prompt_tokens"], 5)
            self.assertEqual(client.stats[0]["completion_tokens"], 2)
            self.assertEqual(client.stats[0]["max_prompt_len"], 3)

    def test_retry_on_transient_error(self):
        with FakeVLLMServer() as server:
            server.config.fail_next = 1
            client = self.make_client(server)
            choices = client.completions([[256, 300]], max_tokens=1)
            self.assertEqual(len(choices), 1)
            self.assertEqual(client.stats[-1]["retries"], 1)

    def test_permanent_error_not_retried(self):
        with FakeVLLMServer() as server:
            server.config.fail_next = 10
            server.config.fail_status = 400
            client = self.make_client(server)
            with self.assertRaises(VLLMError):
                client.completions([[256, 300]], max_tokens=1)
            self.assertEqual(len(client.stats), 0)

    def test_score_nll_and_first_token(self):
        with FakeVLLMServer() as server:
            client = self.make_client(server)
            ids = [256, 300, 301, 302]
            result = client.score([ids], starts=[1])[0]
            expected = -(fake_logprob(300, 1) + fake_logprob(301, 2) + fake_logprob(302, 3))
            self.assertAlmostEqual(result["nll"], expected, places=6)
            self.assertEqual(result["tokens"], 3)
            self.assertEqual(result["missing"], 0)
            self.assertAlmostEqual(result["first_token_nll"], -fake_logprob(300, 1))

    def test_score_missing_entries(self):
        with FakeVLLMServer() as server:
            server.config.omit_last_token_entry = True
            client = self.make_client(server)
            result = client.score([[256, 300, 301]], starts=[1])[0]
            self.assertEqual(result["tokens"], 1)
            self.assertEqual(result["missing"], 1)

    def test_generate_strips_eos(self):
        with FakeVLLMServer() as server:
            server.config.include_eos = True
            client = self.make_client(server)
            generated = client.generate([[256, 300]], max_tokens=4)
            self.assertEqual(len(generated[0]), 1)  # EOS'tan sonrasi atilir

    def test_throughput(self):
        with FakeVLLMServer() as server:
            client = self.make_client(server)
            client.completions([[256, 300, 301]], max_tokens=1)
            summary = client.throughput()
            self.assertEqual(summary["requests"], 1)
            self.assertEqual(summary["prompt_tokens"], 3)
            self.assertGreater(summary["request_seconds"], 0)


class MetricsTests(unittest.TestCase):
    TEXT = (
        "# HELP vllm:prompt_tokens_total x\n"
        'vllm:prompt_tokens_total{model_name="a"} 10.0\n'
        'vllm:prompt_tokens_total{model_name="b"} 5.0\n'
        'vllm:generation_tokens_total{model_name="a"} 2.0\n'
        'vllm:request_success_total{finished_reason="stop"} 1.0\n'
        "gauge_metric 3.5\n"
    )

    def test_parse_prometheus(self):
        values = parse_prometheus(self.TEXT)
        self.assertEqual(values["vllm:prompt_tokens_total"], 15.0)
        self.assertEqual(values["vllm:generation_tokens_total"], 2.0)
        self.assertEqual(values["gauge_metric"], 3.5)
        self.assertEqual(parse_prometheus("bozuk satir !!"), {})

    def test_server_throughput(self):
        before = {"vllm:prompt_tokens_total": 100.0,
                  "vllm:generation_tokens_total": 10.0}
        after = {"vllm:prompt_tokens_total": 300.0,
                 "vllm:generation_tokens_total": 30.0}
        result = server_throughput(before, after, 2.0)
        self.assertTrue(result["metrics_available"])
        self.assertEqual(result["prompt_tokens"], 200.0)
        self.assertEqual(result["prompt_tokens_per_s"], 100.0)
        self.assertEqual(result["generation_tokens_per_s"], 10.0)
        empty = server_throughput({}, {}, 1.0)
        self.assertFalse(empty["metrics_available"])

    def test_metrics_delta(self):
        self.assertEqual(metrics_delta({"a": 1.0, "b": 2.0}, {"a": 3.0, "b": 2.0}),
                         {"a": 2.0, "b": 0.0})
        self.assertEqual(metrics_delta({}, {"a": 3.0}), {"a": 3.0})


if __name__ == "__main__":
    unittest.main()
