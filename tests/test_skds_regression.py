"""Offline contract regression for the public entry point."""
import json
from pathlib import Path
import subprocess
import sys
import unittest

PROBE = 'from unittest.mock import patch\nfrom http.client import RemoteDisconnected\nimport llm_bench_ci as c,io,json,contextlib\nwith patch.object(c,\'run_ci_check\',side_effect=RemoteDisconnected(\'closed\')),contextlib.redirect_stderr(io.StringIO()) as err:\n    try: status=c.main([])\n    except RemoteDisconnected:status=\'uncaught\'\ndef value(t):\n    d=c.evaluate_response(body={\'choices\':[{\'message\':{\'content\':\'{"status":"ok","sum":42,"engine":"test"}\'}}], \'usage\':{\'completion_tokens\':100}, \'timings\':t},elapsed_s=5,min_tok_s=25,max_latency_s=15,required_keys=[\'status\',\'sum\',\'engine\'],expected_values={\'status\':\'ok\',\'sum\':42,\'engine\':str})\n    return [d[\'tok_s\'],d[\'pass\']]\nwith patch.object(c,\'run_ci_check\',return_value={\'pass\':False}),contextlib.redirect_stdout(io.StringIO()):\n    regression=c.main([])\nprint(json.dumps([status,err.getvalue().startswith(\'error:\'),regression,value({}),value({\'predicted_per_second\':40})]))\n'
EXPECTED = [2, True, 1, [20.0, False], [40.0, True]]


class EntryPointRegression(unittest.TestCase):
    def test_contract(self):
        outcome = subprocess.run(
            [sys.executable, "-B", "-c", PROBE],
            cwd=Path(__file__).resolve().parents[1],
            capture_output=True,
            text=True,
            timeout=45,
        )
        self.assertEqual(outcome.returncode, 0, outcome.stderr)
        self.assertEqual(json.loads(outcome.stdout), EXPECTED)


if __name__ == "__main__":
    unittest.main()
