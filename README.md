# llm-bench-ci

Deterministic CI regression gate for local OpenAI-compatible LLM inference servers (`oMLX`, `llama-server`, `vLLM`, `TensorFold`). Fails closed (`exit 1`) if decode `tok/s`, wall-clock latency, or strict JSON schema compliance regresses past your thresholds.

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

## Exit Codes

- `0`: PASS (throughput floor, latency cap, and JSON schema keys all satisfied)
- `1`: FAIL (at least one regression failure listed in `failures[]`)

## Run Tests

```bash
python3 -B -W error -m unittest discover -s tests -v
```

- **Dependencies:** None (Python 3.13 stdlib only)
- **License:** MIT
