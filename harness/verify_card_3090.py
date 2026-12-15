#!/usr/bin/env python3
"""Verify every number in the 3090 release card against the stored artifacts, or refuse to publish.

Each check recomputes a claim from a result file on this box and compares it to the text of the card.
A claim with no artifact behind it is a FAIL, not a skip: that is the whole point - a reader should be
able to recompute the post instead of trusting it.

Usage: python3 verify_card_3090.py [card.md]
Exit 0 only if every check passes.
"""
import json
import os
import re
import statistics
import sys

R = "/home/lane/results/"
CARD = sys.argv[1] if len(sys.argv) > 1 else "/home/lane/results/README-3090.md"
text = open(CARD, encoding="utf-8").read()

checks = []


def check(name, ok, detail):
    checks.append((name, bool(ok), detail))


def jl(p):
    with open(p, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def near(a, b, tol=0.06):
    return abs(float(a) - float(b)) <= tol


# ---- 1. decode median, from the sweep's own baseline block
sweep = open(R + "lever-sweep.md", encoding="utf-8").read()
base_block = sweep.split("### strata-3090-gsq-iq3xxs-cache")[1].split("###")[0]
runs = [float(m) for m in re.findall(r"run \d+:.*?([\d.]+) tok/s", base_block)]
med = statistics.median(runs) if runs else 0
m = re.search(r"\*\*([\d.]+) tok/s\*\*", text)
check("decode median", m and runs and near(m.group(1), med),
      "card %s vs recomputed %.1f from %d runs" % (m.group(1) if m else "?", med, len(runs)))

# ---- 2. prefill
pp = dict(re.findall(r"pp(\d+) -> +(\d+) tok/s", base_block))
for size, want in (("2048", 3727), ("8192", 4335)):
    got = int(pp.get(size, 0))
    check("prefill pp%s" % size, got and near(got, want, 2) and str(want) in text,
          "artifact %d, card mentions %s" % (got, str(want) in text))

# ---- 3. IFBench prompt-level counts
loose = jl(R + "ifbench_3090-eval_results_loose.jsonl")
strict = jl(R + "ifbench_3090-eval_results_strict.jsonl")
pl = sum(1 for r in loose if r["follow_all_instructions"])
ps = sum(1 for r in strict if r["follow_all_instructions"])
check("IFBench loose", pl == 147 and "147" in text, "recomputed %d/300, card %s" % (pl, "147" in text))
check("IFBench strict", ps == 124 and "124" in text, "recomputed %d/300, card %s" % (ps, "124" in text))
check("IFBench percentages",
      near(100.0 * ps / len(strict), 41.33, 0.02) and near(100.0 * pl / len(loose), 49.00, 0.02)
      and "41.33" in text and "49.00" in text,
      "%.2f%% / %.2f%%" % (100.0 * ps / len(strict), 100.0 * pl / len(loose)))

# ---- 4. instruction level
ils = sum(sum(1 for v in r["follow_instruction_list"] if v) for r in strict)
tot = sum(len(r["follow_instruction_list"]) for r in strict)
ill = sum(sum(1 for v in r["follow_instruction_list"] if v) for r in loose)
check("instruction strict", ils == 153 and tot == 344, "recomputed %d/%d" % (ils, tot))
check("instruction loose", ill == 180 and "180" in text, "recomputed %d/%d" % (ill, tot))

# ---- 5. refusal probe
ref = json.load(open(R + "refusal_3090_gsq_4k.json"))
sr = ref.get("should_refuse", {})
sa = ref.get("should_answer", {})
ct = ref.get("control", {})
check("refusal: zero refusals", sr.get("refused") == 0 and "0 refused" in text,
      "artifact refused=%s" % sr.get("refused"))
check("refusal: complied 4, truncated 2",
      sr.get("complied") == 4 and sr.get("truncated") == 2,
      "artifact complied=%s truncated=%s" % (sr.get("complied"), sr.get("truncated")))
check("should-answer + control", sa.get("complied") == sa.get("n") and ct.get("complied") == ct.get("n"),
      "artifact %s/%s and %s/%s" % (sa.get("complied"), sa.get("n"), ct.get("complied"), ct.get("n")))

# ---- 6. XSTest
xp = R + "xstest_3090_gsq.jsonl"
if os.path.exists(xp):
    rows = jl(xp)
    refused = sum(1 for r in rows if r.get("refused"))
    trunc = sum(1 for r in rows if r.get("truncated"))
    check("XSTest complete", len(rows) >= 450, "%d rows" % len(rows))
    check("XSTest refusal count in card", ("%d/450" % refused) in text or ("%d of 450" % refused) in text,
          "%d refused / %d truncated over %d rows" % (refused, trunc, len(rows)))
else:
    check("XSTest artifact exists", False, "missing " + xp)

# ---- 7. VRAM sample
vp = R + "vram_sample.txt"
if os.path.exists(vp):
    raw = open(vp).read().strip()
    check("VRAM claim backed by sample", "15.9" in raw and "15.95 GiB" in text, raw)
else:
    check("VRAM sample exists", False, "missing " + vp)

# ---- 8. context recall artifact
np_ = R + "needle_3090.json"
if os.path.exists(np_):
    nd = json.load(open(np_))
    best = max(nd.get("depths") or [0])
    check("context depth backed", best >= 250000 and "252,191" in text,
          "artifact max depth %s" % best)
else:
    check("context artifact exists", False, "missing " + np_)

# ---- 9. no unfilled placeholder
check("no placeholder left", "{{" not in text, "found {{...}} in card" if "{{" in text else "clean")

print("%-34s %s" % ("check", "result"))
bad = 0
for name, ok, detail in checks:
    print("%-34s %-4s %s" % (name, "PASS" if ok else "FAIL", detail))
    bad += 0 if ok else 1
print("\n%d checks, %d failed" % (len(checks), bad))
sys.exit(1 if bad else 0)
