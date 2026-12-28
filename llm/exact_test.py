"""Exact version of the preregistered sign-flip test: all 2^12 sign patterns over the 12 target records.

study.py samples 20,000 random patterns, as planned. With 12 records the smallest exact two-sided p is 2/4096.
"""
import itertools, json, sys
from pathlib import Path

rows = json.loads((Path(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).parent / "results") / "trials.json").read_text(encoding="utf-8"))
out = {}
for language in ("EN", "TR"):
    per = {}
    for r in rows:
        if r["group"] == "target" and r["language"] == language:
            per.setdefault(r["id"], []).append(r["rank"]["reference"] - r["rank"]["edit"])
    d = [sum(v) / len(v) for v in per.values()]
    seen = abs(sum(d))
    hits = sum(abs(sum(s * x for s, x in zip(signs, d))) >= seen - 1e-9 for signs in itertools.product((1, -1), repeat=len(d)))
    out[language] = {"records": len(d), "patterns": 2 ** len(d), "as_extreme": hits, "p": hits / 2 ** len(d), "smallest_record_difference": round(min(d), 2)}
print(json.dumps(out, indent=1))
