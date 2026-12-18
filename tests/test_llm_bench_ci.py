import http.server
import io
import json
import threading
import unittest
from contextlib import redirect_stdout

import llm_bench_ci


class _MockLLMHandler(http.server.BaseHTTPRequestHandler):
    response_body: dict = {}

    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        _ = self.rfile.read(length)
        raw = json.dumps(self.response_body).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def log_message(self, format, *args):
        return


class TestLlmBenchCi(unittest.TestCase):
    def test_parse_strict_json_rejects_prose_and_markdown(self):
        self.assertEqual(llm_bench_ci.parse_strict_json_object('{"status":"ok","sum":42,"engine":"x"}')["sum"], 42)
        self.assertIsNone(llm_bench_ci.parse_strict_json_object('Here you go: {"status":"ok"}'))
        self.assertIsNone(llm_bench_ci.parse_strict_json_object('```json\n{"status":"ok"}\n```'))

    def test_evaluate_strict_contract_and_nan_protection(self):
        good = {
            "choices": [{"message": {"content": '{"status":"ok","sum":42,"engine":"omlx"}'}}],
            "timings": {"predicted_per_second": 48.5, "predicted_n": 24},
        }
        res = llm_bench_ci.evaluate_response(
            body=good, elapsed_s=1.2, min_tok_s=25.0, max_latency_s=10.0,
            required_keys=["status", "sum", "engine"],
            expected_values={"status": "ok", "sum": 42, "engine": str},
        )
        self.assertTrue(res["pass"])

        wrong_val = {
            "choices": [{"message": {"content": '{"status":"err","sum":"42","engine":""}'}}],
            "timings": {"predicted_per_second": float("nan"), "predicted_n": 24},
        }
        res_bad = llm_bench_ci.evaluate_response(
            body=wrong_val, elapsed_s=1.2, min_tok_s=25.0, max_latency_s=10.0,
            required_keys=["status", "sum", "engine"],
            expected_values={"status": "ok", "sum": 42, "engine": str},
        )
        self.assertFalse(res_bad["pass"])
        self.assertIn("tok_s_non_finite", res_bad["failures"])
        self.assertEqual(len(res_bad["mismatched_fields"]), 3)

    def test_validate_url_rejects_non_http(self):
        with self.assertRaises(ValueError):
            llm_bench_ci.validate_url("file:///etc/passwd")

    def test_end_to_end_local_mock_server(self):
        _MockLLMHandler.response_body = {
            "choices": [{"message": {"content": '{"status":"ok","sum":42,"engine":"mock"}'}}],
            "timings": {"predicted_per_second": 55.0, "predicted_n": 20},
        }
        srv = http.server.HTTPServer(("127.0.0.1", 0), _MockLLMHandler)
        port = srv.server_address[1]
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = llm_bench_ci.main([
                    "--url", f"http://127.0.0.1:{port}/v1/chat/completions",
                    "--model", "mock-model",
                    "--min-tok-s", "30.0",
                ])
            self.assertEqual(rc, 0)
            out = json.loads(buf.getvalue())
            self.assertTrue(out["pass"])
            self.assertEqual(out["tok_s"], 55.0)
        finally:
            srv.shutdown()
            srv.server_close()


if __name__ == "__main__":
    unittest.main()
