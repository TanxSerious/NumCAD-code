"""Build a normalized plan-v3 dataset, preserving source row order.

usage: build_norm_dataset.py INPUT_JSON FRAMES_JSONL OUTPUT_JSON
"""
import ast
import json
import re
import sys

from normfmt import normalize
from planfmt import add_plan, plan_lines, split_plan, structure

src, frames, dst = sys.argv[1:4]
rows = json.load(open(src))
fr = {j["id"]: j for j in map(json.loads, open(frames))}
FINE = re.compile(r"\d\.\d{2}")
out = []
for i, row in enumerate(rows):
    as_str = isinstance(row["conversations"], str)
    conv = ast.literal_eval(row["conversations"]) if as_str else row["conversations"]
    code = split_plan(conv[-1]["value"])[1]
    f = fr[i]
    if not f["ok"]:
        out.append(row)
        continue
    norm = normalize(code, f["c"], f["e"])
    new = add_plan(norm)
    if new is None:
        raise SystemExit(f"row {i}: normalized code does not trace")
    plan, back = split_plan(new)
    if back != norm:
        raise SystemExit(f"row {i}: removing the plan does not restore the code")
    if plan_lines(structure(back)) != plan:
        raise SystemExit(f"row {i}: plan does not round-trip")
    if any(FINE.search(l) for l in plan):
        raise SystemExit(f"row {i}: plan holds a fine literal: {plan}")
    conv = [dict(c) for c in conv]
    conv[-1]["value"] = new
    out.append({**row, "conversations": str(conv) if as_str else conv})
json.dump(out, open(dst, "w"))
