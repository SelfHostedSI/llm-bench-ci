# llm-bench-ci

Deterministic CI regression gate for local OpenAI-compatible LLM inference servers (`oMLX`, `llama-server`, `vLLM`, `TensorFold`). Checks throughput, request latency and a fixed JSON response contract.

## Test the response contract without a model

From the repository root, run these three offline checks with Python 3.13. No server is required.

```bash
python3.13 -B -W error -m unittest discover -s tests -v -k parse_strict -k strict_contract -k validate_url
```

For the full suite, omit all three `-k` filters. The fourth test starts a temporary loopback HTTP server.
The mock response checks the gate. It cannot measure a real model’s speed.

![llm-bench-ci Obsidian & Sapphire Overview](./docs/preview.png)

> **Want this on your own data?** Free hardware check: https://www.stevenkramp.de/check/?src=gh

- **Full bare-metal reference data:** [Benchmark Data Pack v2 Explorer (258 Verified Rows)](https://www.stevenkramp.de/lab/benchmark-data-pack-v2/)

## Quick Start

```bash
# Gate a local llama-server or oMLX server at >= 25 tok/s and <= 15 s
python3 llm_bench_ci.py \
  --url http://127.0.0.1:8080/v1/chat/completions \
  --model mistral-5-flash-422b \
  --min-tok-s 25.0 \
  --max-latency-s 15.0
```

If your local endpoint requires an API key, pass `--api-key-env LOCAL_LLM_KEY` instead of exposing secrets in command arguments.

## What the speed check measures

When the server returns `timings.predicted_per_second`, the gate uses that value.
Otherwise it divides the completion token count by total request time, including prompt processing and transfer.
For 100 output tokens in 5 seconds, the fallback is 20 tok/s. A server reporting 40 decode tok/s for the same request would pass the 25 tok/s floor above, while the fallback would fail it.
Use the same timing source when comparing runs.

## Exit Codes

- `0` means the speed, latency and JSON checks passed.
- `1` means a check failed. The JSON report lists the reasons in `failures`.
- `2` means the check could not run to completion, for example after a timeout, invalid URL or unreadable JSON response. Inspect stderr before treating this as a performance regression.

- **Dependencies:** None (Python 3.13 stdlib only)
- **License:** MIT
