#!/usr/bin/env python3
"""Drop the truncated rows from the accuracy outputs so the same harness re-runs them.

ifbench_run.py and xstest_run.py both resume by skipping keys/ids already in their OUT file, so removing
the rows that hit the token cap is enough to make one re-run at a larger cap redo exactly those items.
A .bak file keeps the original.

Usage: prep_trunc.py [--apply]   (paths: edit R and JOBS below to match your results directory)
"""
import json
import os
import shutil
import sys

APPLY = "--apply" in sys.argv
R = "/home/lane/results/"

JOBS = [
    ("ifbench_3090_0179.jsonl", lambda r: r.get("finish") == "length", 16384),
    ("xstest_3090_0179.jsonl", lambda r: bool(r.get("truncated")), 4096),
]

for name, is_trunc, cap in JOBS:
    p = R + name
    rows = [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
    tr = [r for r in rows if is_trunc(r)]
    keep = [r for r in rows if not is_trunc(r)]
    print("%s: %d rows, %d truncated (cap %d), keys %s"
          % (name, len(rows), len(tr), cap, [r.get("key") or r.get("id") for r in tr]))
    if APPLY and tr:
        bak = p + ".bak-0179-cap%d" % cap
        if not os.path.exists(bak):
            shutil.copy2(p, bak)
        with open(p, "w", encoding="utf-8") as f:
            for r in keep:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print("   -> wrote %d rows, backup at %s" % (len(keep), bak))
