#!/usr/bin/env python3.13
"""llm-bench-ci — Deterministic Local LLM Regression Gate for CI Pipelines (MIT License).

Zero external dependencies (Python 3.13 stdlib).
Validates any OpenAI-compatible local endpoint against:
  - minimum tok/s floor (finite-checked)
  - maximum wall-clock latency cap (finite-checked)
  - strict top-level JSON contract & typed field verification
  - redirects disabled by default to prevent Bearer credential forwarding
Exits 0 on PASS, 1 on regression failure, 2 on invalid arguments/network error.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

__version__ = "1.0.0"


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise urllib.error.HTTPError(
            req.full_url, code, f"Redirects disabled for credential safety (-> {newurl})", headers, fp
        )


def parse_strict_json_object(text: str) -> dict[str, Any] | None:
    """Parse strictly a top-level JSON object (no surrounding prose allowed)."""
    s = (text or "").strip()
    if not (s.startswith("{") and s.endswith("}")):
        return None
    try:
        obj = json.loads(s)
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


def validate_url(url: str) -> str:
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError(f"Invalid endpoint URL (must be http/https): {url!r}")
    return url


def evaluate_response(
    *,
    body: dict[str, Any],
    elapsed_s: float,
    min_tok_s: float,
    max_latency_s: float,
    required_keys: list[str],
    expected_values: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if not (math.isfinite(min_tok_s) and min_tok_s >= 0):
        raise ValueError("min_tok_s must be a finite number >= 0")
    if not (math.isfinite(max_latency_s) and max_latency_s > 0):
        raise ValueError("max_latency_s must be a finite number > 0")
    if not (math.isfinite(elapsed_s) and elapsed_s >= 0):
        raise ValueError("elapsed_s must be a finite number >= 0")

    msg = ((body.get("choices") or [{}])[0].get("message") or {})
    content = (msg.get("content") or "").strip()
    timings = body.get("timings") or {}
    usage = body.get("usage") or {}
    toks = int(usage.get("completion_tokens") or timings.get("predicted_n") or 0)
    raw_tps = timings.get("predicted_per_second")
    if raw_tps is not None:
        try:
            tps = float(raw_tps)
        except (TypeError, ValueError):
            tps = float("nan")
    else:
        tps = (toks / elapsed_s) if elapsed_s > 0 else 0.0

    parsed = parse_strict_json_object(content)
    missing = [k for k in required_keys if not (isinstance(parsed, dict) and k in parsed)]
    mismatched: list[str] = []
    if isinstance(parsed, dict) and expected_values:
        for k, expected in expected_values.items():
            if k not in parsed:
                continue
            val = parsed[k]
            if isinstance(expected, type):
                if not isinstance(val, expected) or (expected is str and not val.strip()):
                    mismatched.append(f"{k}:type")
            elif type(val) is not type(expected) or val != expected:
                mismatched.append(f"{k}:value")

    failures: list[str] = []
    if not math.isfinite(tps):
        failures.append("tok_s_non_finite")
    elif tps < min_tok_s:
        failures.append(f"tok_s_below_floor:{tps:.2f}<{min_tok_s:.2f}")
    if elapsed_s > max_latency_s:
        failures.append(f"latency_above_cap:{elapsed_s:.2f}s>{max_latency_s:.2f}s")
    if required_keys and (parsed is None or missing):
        failures.append(f"json_schema_failed:missing={missing}")
    if mismatched:
        failures.append(f"json_contract_failed:{mismatched}")

    return {
        "pass": len(failures) == 0,
        "tok_s": round(tps, 2) if math.isfinite(tps) else None,
        "elapsed_s": round(elapsed_s, 3),
        "completion_tokens": toks,
        "json_valid": parsed is not None,
        "missing_keys": missing,
        "mismatched_fields": mismatched,
        "failures": failures,
    }


def run_ci_check(
    *,
    url: str,
    model: str,
    min_tok_s: float = 20.0,
    max_latency_s: float = 30.0,
    headers: dict[str, str] | None = None,
) -> dict[str, Any]:
    validate_url(url)
    prompt = 'Return strictly compact JSON with keys "status" ("ok"), "sum" (42), "engine" (string). No markdown.'
    payload = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 1024,
        "temperature": 0.0,
    }).encode("utf-8")
    hdrs = {"Content-Type": "application/json"}
    if headers:
        hdrs.update(headers)
    opener = urllib.request.build_opener(_NoRedirectHandler())
    t0 = time.monotonic()
    req = urllib.request.Request(url, data=payload, headers=hdrs, method="POST")
    with opener.open(req, timeout=max(30, int(max_latency_s) + 15)) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    elapsed = time.monotonic() - t0
    return evaluate_response(
        body=body,
        elapsed_s=elapsed,
        min_tok_s=min_tok_s,
        max_latency_s=max_latency_s,
        required_keys=["status", "sum", "engine"],
        expected_values={"status": "ok", "sum": 42, "engine": str},
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Local LLM CI Regression Gate")
    ap.add_argument("--version", action="version", version=f"llm-bench-ci {__version__}")
    ap.add_argument("--url", default="http://127.0.0.1:8080/v1/chat/completions")
    ap.add_argument("--model", default="local-model")
    ap.add_argument("--min-tok-s", type=float, default=20.0)
    ap.add_argument("--max-latency-s", type=float, default=30.0)
    ap.add_argument("--api-key-env", default="", help="Env var name holding Bearer token (optional)")
    ap.add_argument("--header", action="append", default=[], help="Extra header Key:Value")
    args = ap.parse_args(argv)
    extra: dict[str, str] = {}
    if args.api_key_env:
        tok = os.environ.get(args.api_key_env, "").strip()
        if tok:
            extra["Authorization"] = f"Bearer {tok}"
    for h in args.header:
        if ":" in h:
            k, v = h.split(":", 1)
            extra[k.strip()] = v.strip()
    try:
        res = run_ci_check(url=args.url, model=args.model, min_tok_s=args.min_tok_s, max_latency_s=args.max_latency_s, headers=extra)
    except (ValueError, urllib.error.URLError, ConnectionError, TimeoutError, json.JSONDecodeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(res, indent=2))
    return 0 if res["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
