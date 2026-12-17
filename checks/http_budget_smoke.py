"""Exercise the actual CLI against a budget-limited official practice server.

Explicitly opt in: two accepted images per level; no fit or scoring.
"""
import json
import math
from http.server import ThreadingHTTPServer
from pathlib import Path
import subprocess
import sys
import tempfile
import threading

from tem_twin3.column_oracle.client import ColumnClient
from tem_twin3.column_oracle.server import Service, make_handler


def check(level, size, folder):
    # First two settings cost 0.5 and 0.25. A third must be rejected.
    service = Service(level, 3, budget=0.75, time_limit_s=300)
    with ThreadingHTTPServer(("127.0.0.1", 0), make_handler(service)) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            port = server.server_port
            out = folder / f"{level}_3.json"
            run = subprocess.run(
                [sys.executable, "-B", "solve.py", "--level", level, "--seed", "3",
                 "--url", f"http://127.0.0.1:{port}", "--out", str(out), "--team", "test"],
                check=True, stdout=subprocess.PIPE, text=True, timeout=330,
            )
            client = ColumnClient(port=port)
            info = client.info()
            roster = {f"{el}.{k}" for el, keys in client.hidden_parameters().items() for k in keys}
        finally:
            server.shutdown()
            thread.join()
    sub = json.loads(out.read_text(encoding="utf-8"))
    status = json.loads(run.stdout)
    tags = sub["identifiability"]
    values = {f"{el}.{k}": pair for el, fields in sub["estimates"].items() for k, pair in fields.items()}
    if (info["acquisitions"] != 2 or sub["acquisitions"] != info["budget_used"]
            or info["budget_used"] != 0.75 or sub["level"] != level or sub["seed"] != 3
            or len(tags) != size or set(tags.values()) != {"not"} or sub["team"] != "test"
            or tags.keys() != roster or values.keys() != roster
            or not all(math.isfinite(x) and math.isfinite(sd) and sd > 0 for x, sd in values.values())
            or status["status"] != "fallback_kept" or status["server_budget_used"] != 0.75
            or "acquisition budget of" not in status["reason"]):
        raise RuntimeError(f"Unexpected {level} result")
    print(f"{level}: two images, 0.750 units, {size} fallback estimates", flush=True)


if __name__ == "__main__":
    if sys.argv[1:] != ["--practice-budget-test"]:
        raise SystemExit("Pass --practice-budget-test to spend six local practice frames.")
    with tempfile.TemporaryDirectory() as tmp:
        for name, count in (("L1", 18), ("L2", 33), ("L3", 52)):
            check(name, count, Path(tmp))
