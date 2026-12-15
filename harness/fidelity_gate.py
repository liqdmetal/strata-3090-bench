#!/usr/bin/env python3
"""Fidelity gate with offline compare, for a box that can only run one config at a time.

Three modes:
  MODE=capture   URL/KEY + OUT -> write {prompt, tokens, top-k logprobs} for each prompt
  MODE=compare   A=file B=file -> KL at every aligned position across the two captures
  MODE=live      URL_A/KEY_A + URL_B/KEY_B -> capture both now and compare (needs both lanes up)

Why capture-then-compare exists: a 24 GB box holds one lane, so two configs cannot be live at once and a
simultaneous comparison would silently compare two different runs. Captures are portable evidence: the
same probe can be re-scored later against a different config without re-running the model.

KL is taken over the union of each position's top-k with unseen tokens floored at -20, so an arm cannot
dodge mass by omitting a token from its top-k. The comparison stops at the first token divergence and
reports that index separately, because positions stop being comparable after it.

Control: capture the same lane twice, then compare. Any KL above zero there is measurement error.
"""
import json
import math
import os
import statistics
import urllib.request

MODE = os.environ.get("MODE", "live")
K = int(os.environ.get("K", "48"))
NPROMPTS = int(os.environ.get("NPROMPTS", "12"))
FLOOR = -20.0

PROMPTS = [
    "Explain in one paragraph why a diesel engine needs a glow plug in cold weather.",
    "Write a Python function that returns the median of a list without importing statistics.",
    'Return JSON only: {"city":"Edmonton","province":"Alberta","population":1010899}',
    "List four risks of running a 24 GB GPU at 100% utilization for six hours.",
    "Summarise the difference between TCP and UDP in three sentences.",
    "Write a SQL query that finds duplicate invoice numbers in a table named invoices.",
    "Describe how speculative decoding changes memory traffic during token generation.",
    "Explain what a grace period is in a commercial lease, briefly.",
    "Compute 17 * 23 and explain the steps in one sentence.",
    "Rewrite this sentence more formally: we gotta fix the pump before it quits.",
    "Give one reason a page cache might starve a large model loader on Linux.",
    "Name the trade-off between 4-bit and 8-bit KV cache at a 256k context, in two sentences.",
]


def ask(url, key, prompt):
    body = {"model": "default", "messages": [{"role": "user", "content": prompt}],
            "max_tokens": K, "temperature": 0.0, "logprobs": True, "top_logprobs": 20}
    hdrs = {"Content-Type": "application/json"}
    if key:
        hdrs["Authorization"] = "Bearer " + key
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers=hdrs)
    with urllib.request.urlopen(req, timeout=1800) as r:
        d = json.loads(r.read())
    lp = (d["choices"][0].get("logprobs") or {})
    seq = lp.get("reasoning_content") or lp.get("content") or []
    out = []
    for e in seq:
        tops = {}
        for t in (e.get("top_logprobs") or []):
            if t.get("token") is not None:
                tops[t["token"]] = max(tops.get(t["token"], FLOOR), t.get("logprob", FLOOR))
        if e.get("token"):
            tops.setdefault(e["token"], e.get("logprob", FLOOR))
        out.append({"token": e.get("token") or "", "tops": tops})
    return out


def capture(url, key, out_path, label):
    rows = []
    for i, p in enumerate(PROMPTS[:NPROMPTS]):
        seq = ask(url, key, p)
        rows.append({"i": i, "prompt": p, "seq": seq})
        print("  captured prompt %2d | %d positions | %s" % (i, len(seq), label), flush=True)
    json.dump({"label": label, "k": K, "rows": rows}, open(out_path, "w"), indent=1)
    print("wrote", out_path)


def kl(p, q):
    total = 0.0
    for tok in set(p) | set(q):
        lp, lq = p.get(tok, FLOOR), q.get(tok, FLOOR)
        total += math.exp(lp) * (lp - lq)
    return max(0.0, total) / math.log(2)      # bits


def compare(a_path, b_path):
    A = json.load(open(a_path))
    B = json.load(open(b_path))
    rows = []
    for ra, rb in zip(A["rows"], B["rows"]):
        if ra["prompt"] != rb["prompt"]:
            raise SystemExit("prompt mismatch: captures are not the same probe")
        div, kls = None, []
        for j, (ea, eb) in enumerate(zip(ra["seq"], rb["seq"])):
            if ea["token"] != eb["token"]:
                div = j
                break
            kls.append(kl(ea["tops"], eb["tops"]))
        m = (sum(kls) / len(kls)) if kls else None
        rows.append({"i": ra["i"], "divergence": div, "aligned": len(kls), "mean_kl_bits": m})
        print("  prompt %2d | first divergence %s | aligned %2d | mean KL %s bits"
              % (ra["i"], ("none" if div is None else str(div)), len(kls),
                 ("%.4f" % m) if m is not None else "-"))
    al = [r["mean_kl_bits"] for r in rows if r["mean_kl_bits"] is not None]
    dv = [r["divergence"] for r in rows if r["divergence"] is not None]
    print("\n%s vs %s: %d prompts | median mean-KL %s bits | diverged %d/%d | median first divergence %s"
          % (A.get("label", "A"), B.get("label", "B"), len(rows),
             ("%.4f" % statistics.median(al)) if al else "-", len(dv), len(rows),
             (str(statistics.median(dv))) if dv else "none"))
    if al:
        print("worst prompt %.4f bits | best %.4f" % (max(al), min(al)))


if MODE == "capture":
    capture(os.environ["URL"], os.environ.get("KEY", ""), os.environ["OUT"],
            os.environ.get("LABEL", "arm"))
elif MODE == "compare":
    compare(os.environ["A"], os.environ["B"])
else:
    capture(os.environ["URL_A"], os.environ.get("KEY_A", ""), "/tmp/_fg_a.json", "A")
    capture(os.environ["URL_B"], os.environ.get("KEY_B", ""), "/tmp/_fg_b.json", "B")
    compare("/tmp/_fg_a.json", "/tmp/_fg_b.json")
