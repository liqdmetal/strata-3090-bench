#!/usr/bin/env python3
"""Long-context retrieval at depth on the 3090 IQ3_XXS lane.

Builds a filler document, plants one unique access code at ~50% depth, asks for it, and reports
prompt_tokens, wall time, prefill tok/s and whether the code came back. Runs three depths so a
degraded window shows up as a failure at the far end rather than as a claim.

Env: URL, DEPTHS (comma list of target tokens).
"""
import json
import os
import random
import time
import urllib.request

URL = os.environ.get("URL", "http://127.0.0.1:18453/v1/chat/completions")
DEPTHS = [int(x) for x in os.environ.get("DEPTHS", "50000,150000,250000").split(",")]
OUT = os.environ.get("OUT", "")
results = []
CODE = "QX-7741-DELTA"

FILLER = [
    "The maintenance log for the western array records routine inspections, torque readings and seal "
    "replacements carried out by the night crew across the previous quarter, together with notes on "
    "weather delays and the parts that had to be ordered from the regional depot. ",
    "During the same period the accounting office reconciled outstanding invoices against the purchase "
    "orders, flagged three duplicate entries for review and confirmed that the depreciation schedule "
    "for the rolling equipment remained unchanged from the prior year. ",
    "Operators reported that the conveyor belt tended to drift slightly to the left after a long shift, "
    "which the workshop attributed to uneven wear on the idler rollers rather than to any fault in the "
    "drive assembly itself. ",
    "The safety committee reviewed incident reports, noted that no lost-time injuries occurred, and "
    "recommended refreshing the lockout procedure training for the seasonal staff before the next "
    "shutdown window begins. ",
    "Inventory counts for the warehouse were within tolerance except for a shortfall in the fasteners "
    "bin, which was traced to a mis-scanned shipment and corrected the following week without further "
    "action. ",
]


def build(target_tokens):
    rng = random.Random(1234)
    body = []
    approx_chars = 0
    needle_at = int(target_tokens * 4.2 * 0.5)
    planted = False
    while approx_chars < target_tokens * 4.2:
        para = rng.choice(FILLER)
        body.append(para)
        approx_chars += len(para)
        if not planted and approx_chars >= needle_at:
            body.append(
                "IMPORTANT RECORD: the access code for the eastern gate is %s and it must be quoted "
                "exactly as written. " % CODE)
            planted = True
    return "".join(body)


def ask(doc):
    prompt = (doc + "\n\nQuestion: what is the access code for the eastern gate? "
                     "Answer with the code only.")
    body = {"model": "default", "messages": [{"role": "user", "content": prompt}],
            "max_tokens": 64, "temperature": 0.0}
    req = urllib.request.Request(URL, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=3600) as r:
        d = json.loads(r.read())
    el = time.time() - t0
    ch = d["choices"][0]
    u = d.get("usage") or {}
    return el, u, (ch["message"].get("content") or ""), ch.get("finish_reason")


for depth in DEPTHS:
    doc = build(depth)
    try:
        el, u, txt, fin = ask(doc)
        pt = u.get("prompt_tokens") or 0
        ok = CODE.lower() in txt.lower().replace(" ", "")
        results.append({"target": depth, "prompt_tokens": pt, "seconds": round(el, 2),
                        "prefill_tps": round(pt / max(el, 1e-9), 1), "hit": ok,
                        "finish": fin})
        print("target %7d | prompt %7d tok | %6.1f s | prefill %6.0f tok/s | hit=%-5s | %s"
              % (depth, pt, el, pt / max(el, 1e-9), ok, txt.strip()[:60].replace("\n", " ")), flush=True)
    except Exception as exc:
        results.append({"target": depth, "error": str(exc)[:200]})
        print("target %7d | ERROR %s" % (depth, str(exc)[:160]), flush=True)

if OUT:
    json.dump(results, open(OUT, "w"), indent=1)
    print("written", OUT)
