import json
import subprocess
import sys
import threading
import time
from pathlib import Path

from fastapi import APIRouter, HTTPException, Query

from backend.orderbook import LIVE_FILE

router = APIRouter(prefix="/api/market-making")

ROOT = Path(__file__).resolve().parent.parent
CACHE_SECONDS = 600
TIMEOUT_SECONDS = 300

_lock = threading.Lock()
_running = None
_results = {}  # parameters -> (finished_at, result or None, error or None)


@router.get("/live")
def live(since: int = Query(default=0, ge=0)):
    """Current book. `since` (ms) limits the heatmap to newer columns."""
    try:
        data = json.loads(LIVE_FILE.read_text())
    except (OSError, ValueError) as error:
        raise HTTPException(status_code=503, detail="The order book recorder is not running.") from error
    data["columns"] = [column for column in data["columns"] if column["t"] > since]
    data["ageSeconds"] = round(time.time() - data["updated"] / 1000, 1)
    return data


def _run(key):
    global _running
    result = error = None
    try:
        command = [sys.executable, "-m", "backend.market_making"]
        for name, value in key:
            command += [f"--{name}", str(value)]
        process = subprocess.run(
            command, cwd=ROOT, capture_output=True, text=True, timeout=TIMEOUT_SECONDS,
        )
        if process.returncode == 0:
            result = json.loads(process.stdout)
        else:
            lines = process.stderr.strip().splitlines()
            print(process.stderr, file=sys.stderr)
            error = lines[0] if len(lines) == 1 else "The backtest failed."
    except subprocess.TimeoutExpired:
        error = "The backtest took too long. Choose fewer hours."
    except Exception as failure:
        error = str(failure)
    with _lock:
        _results[key] = (time.time(), result, error)
        while len(_results) > 20:
            _results.pop(next(iter(_results)))
        _running = None


@router.get("/backtest")
def backtest(
    hours: float = Query(default=6, ge=0.5, le=12),
    size: float = Query(default=0.01, ge=0.001, le=1),
    max_inventory: float = Query(default=0.05, ge=0.001, le=10),
    half_spread_bps: float = Query(default=2, ge=0.05, le=50),
    risk: float = Query(default=0.05, ge=0.001, le=2),
    horizon: float = Query(default=60, ge=1, le=3600),
    latency_ms: float = Query(default=100, ge=0, le=5000),
    fee_bps: float = Query(default=0, ge=-5, le=50),
):
    """Poll until status is complete. One backtest runs at a time."""
    global _running
    if max_inventory < size:
        raise HTTPException(status_code=422, detail="The inventory limit must be at least one order.")
    key = (
        ("hours", hours), ("size", size), ("max-inventory", max_inventory),
        ("half-spread-bps", half_spread_bps), ("risk", risk), ("horizon", horizon),
        ("latency-ms", latency_ms), ("fee-bps", fee_bps),
    )
    with _lock:
        known = _results.get(key)
        if known and time.time() - known[0] < CACHE_SECONDS:
            if known[2]:
                del _results[key]
                raise HTTPException(status_code=409, detail=known[2])
            return {"status": "complete", "data": known[1]}
        if _running == key:
            return {"status": "running"}
        if _running is not None:
            return {"status": "waiting"}
        _running = key
    threading.Thread(target=_run, args=(key,), daemon=True).start()
    return {"status": "running"}
