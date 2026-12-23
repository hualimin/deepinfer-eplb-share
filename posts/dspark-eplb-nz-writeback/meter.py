"""Local vLLM counter snapshots. Run on the server, using a dedicated endpoint."""

import argparse
import hashlib
import json
import math
import re
import time
from pathlib import Path
from urllib.request import HTTPRedirectHandler, ProxyHandler, build_opener


class LocalOnly(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


OPENER = build_opener(ProxyHandler({}), LocalOnly())
SPEC = {"drafts": "N", "draft_tokens": "D", "verified_tokens": "V", "accepted_tokens": "A"}
KEYS = {"vllm:spec_decode_num_" + k + "_total": v for k, v in SPEC.items()}
KEYS["vllm:request_success_total"] = "requests"
SAMPLE = re.compile(r"^([:\w]+)(\{.*\})?\s+(\S+)")


def now():
    return time.time_ns() // 1_000_000


def parse(body):
    values = {}
    engines = {}
    started = None
    for line in body.splitlines():
        m = SAMPLE.match(line)
        if not m:
            continue
        name, labels, raw = m.groups()
        if name == "process_start_time_seconds" and not labels:
            started = float(raw)
        if name not in KEYS:
            continue
        tag = KEYS[name]
        counter = float(raw)
        if not counter.is_integer() or counter < 0:
            raise ValueError("invalid counter")
        # Keep each request finish reason separate to detect individual resets.
        key = tag + "." + hashlib.sha256((labels or "").encode()).hexdigest()
        if key in values:
            raise ValueError("duplicate series")
        values[key] = int(counter)
        if tag != "requests":
            engines.setdefault(labels, set()).add(tag)
    required = {"N", "D", "A"}
    if any("V" in tags for tags in engines.values()):
        required.add("V")
    if not engines or any(tags != required for tags in engines.values()):
        raise ValueError("missing or incomplete speculative counters")
    return {"host_ms": now(), "started": started, "series": values, "engines": len(engines)}


def read(port):
    with OPENER.open(f"http://localhost:{port}/metrics", timeout=5) as response:
        return parse(response.read().decode("utf-8"))


def diff(start, end):
    if end["host_ms"] <= start["host_ms"]:
        raise ValueError("timestamps out of order")
    a, b = start["series"], end["series"]
    if start["started"] != end["started"] or a.keys() != b.keys():
        raise ValueError("process or series changed")
    totals = {t: 0 for t in KEYS.values()}
    seen = set()
    for key, old in a.items():
        delta = b[key] - old
        if delta < 0:
            raise ValueError("counter reset")
        tag = key.partition(".")[0]
        totals[tag] += delta
        seen.add(tag)
    n, d, v, accepted = (totals[k] for k in ("N", "D", "V", "A"))
    if "V" not in seen:
        totals["V"] = None
    if "requests" not in seen:
        totals["requests"] = None
    valid = (accepted <= v <= d if "V" in seen else accepted <= d) and bool(n) == bool(d)
    return {
        "start_ms": start["host_ms"],
        "host_ms": end["host_ms"],
        "engines": end["engines"],
        "status": "partial" if not valid else ("ok" if d else "idle"),
        **totals,
        "accept_pct": round(100 * accepted / d, 4) if valid and d else None,
        "verified_pct": round(100 * v / d, 4) if valid and d and "V" in seen else None,
        "accept_given_verified_pct": round(100 * accepted / v, 4) if valid and v else None,
        "mean": round(1 + accepted / n, 4) if valid and n else None,
    }


def emit(row):
    print(json.dumps(row, allow_nan=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="cmd", required=True)
    snap = commands.add_parser("snap")
    snap.add_argument("output", type=Path)
    watch = commands.add_parser("watch")
    for sub in (snap, watch):
        sub.add_argument("--port", type=int, default=8900)
    watch.add_argument("--seconds", type=float, default=900)
    watch.add_argument("--interval", type=float, default=10)
    delta = commands.add_parser("diff")
    delta.add_argument("before", type=Path)
    delta.add_argument("after", type=Path)
    delta.add_argument("--expect", type=int)
    args = parser.parse_args()
    if args.cmd == "diff":
        before, after = (json.loads(p.read_text(encoding="utf-8")) for p in (args.before, args.after))
        result = diff(before, after)
        if args.expect is not None and result["requests"] != args.expect:
            result["status"] = "request_count_mismatch"
        emit(result)
        return int(result["status"] != "ok")
    if not 1 <= args.port <= 65535:
        parser.error("invalid port")
    if args.cmd == "snap":
        result = read(args.port)
        with args.output.open("x", encoding="utf-8") as out:
            json.dump(result, out, allow_nan=False)
        emit({"host_ms": result["host_ms"], "engines": result["engines"], "status": "saved"})
        return 0
    if not all(math.isfinite(x) and x >= 0.5 for x in (args.seconds, args.interval)):
        parser.error("duration and interval must be at least 0.5 seconds")
    old = None
    deadline = time.monotonic() + args.seconds
    while True:
        tick = time.monotonic()
        try:
            current = read(args.port)
            try:
                emit(diff(old, current) if old else {"host_ms": current["host_ms"], "status": "baseline"})
            except ValueError:
                emit({"host_ms": current["host_ms"], "status": "reset_or_series_change"})
            old = current
        except (ValueError, OSError) as err:
            old = None
            emit({"host_ms": now(), "status": "gap", "error": type(err).__name__})
        if time.monotonic() >= deadline:
            break
        time.sleep(max(0.0, min(deadline, tick + args.interval) - time.monotonic()))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, KeyError, TypeError) as exc:
        emit({"host_ms": now(), "status": "invalid_input_or_endpoint", "error": type(exc).__name__})
        raise SystemExit(2) from None
