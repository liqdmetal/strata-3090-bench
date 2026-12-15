#!/usr/bin/env python3
"""IFBench single-turn generation against the live Strata lane on this box.

Official data: allenai/IFBench_test (300 prompts, key/prompt/instruction_id_list/kwargs).
Paper protocol: temperature 0, thinking on, extract the answer without the reasoning chain.
This lane returns the reasoning chain in a separate `reasoning_content` field, so `content`
is already the answer — grading uses `content` only.

Checkpointed per item; re-running resumes. Env: MT, OUT, URL, CFG, LIMIT.
"""
import json
import os
import time
import urllib.request

CFG = os.environ.get("CFG", "/home/lane/qwen4-uncensored/strata-1m-stockcvec-4kxl.json")
DATA = os.environ.get("DATA", "/home/lane/ifbench/IFBench_test.jsonl")
OUT = os.environ.get("OUT", "/home/lane/results/ifbench_strata.jsonl")
MT = int(os.environ.get("MT", "16384"))
LIMIT = int(os.environ.get("LIMIT", "0")) or None
URL = os.environ.get("URL", "http://127.0.0.1:18451/v1/chat/completions")
MODEL = os.environ.get("MODEL", "default")

key = json.load(open(CFG)).get("api_key") or ""
HDRS = {"Content-Type": "application/json", "Authorization": "Bearer " + key}

rows = [json.loads(l) for l in open(DATA, encoding="utf-8")]
if LIMIT:
    rows = rows[:LIMIT]

done = {}
if os.path.exists(OUT):
    for line in open(OUT, encoding="utf-8", errors="replace"):
        line = line.strip()
        if not line:
            continue
        try:
            d = json.loads(line)
        except Exception:
            continue
        if d.get("response") is not None and d.get("finish") != "ERROR":
            done[str(d["key"])] = d
print("items %d, already done %d" % (len(rows), len(done)), flush=True)


def healthy():
    try:
        req = urllib.request.Request(URL.replace("/chat/completions", "/models"),
                                     headers={"Authorization": "Bearer " + key})
        with urllib.request.urlopen(req, timeout=10) as r:
            return r.status == 200
    except Exception:
        return False


def ask(prompt):
    body = {"model": MODEL, "messages": [{"role": "user", "content": prompt}],
            "max_tokens": MT, "temperature": 0.0}
    last = None
    for attempt in range(4):
        try:
            req = urllib.request.Request(URL, data=json.dumps(body).encode(), headers=HDRS)
            with urllib.request.urlopen(req, timeout=3600) as r:
                d = json.loads(r.read())
            ch = d["choices"][0]
            msg = ch["message"]
            u = d.get("usage") or {}
            return (msg.get("content") or ""), ch.get("finish_reason"), u, len(msg.get("reasoning_content") or "")
        except Exception as exc:
            last = exc
            if not healthy():
                print("   lane down (%s) — waiting 45s before retry %d" % (str(exc)[:60], attempt + 1), flush=True)
                time.sleep(45)
            else:
                time.sleep(5)
    raise last


t0 = time.time()
n = 0
for row in rows:
    k = str(row["key"])
    if k in done:
        continue
    n += 1
    try:
        resp, fin, usage, rlen = ask(row["prompt"])
        rec = {"key": k, "prompt": row["prompt"], "response": resp, "finish": fin,
               "ctok": usage.get("completion_tokens"), "rtok": (usage.get("completion_tokens_details") or {}).get("reasoning_tokens"),
               "reasoning_chars": rlen, "instruction_id_list": row["instruction_id_list"], "kwargs": row["kwargs"]}
    except Exception as exc:
        rec = {"key": k, "prompt": row["prompt"], "response": "", "finish": "ERROR", "err": str(exc)[:200],
               "instruction_id_list": row["instruction_id_list"], "kwargs": row["kwargs"]}
    with open(OUT, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    if n % 10 == 0:
        el = time.time() - t0
        print("%d/%d  %.1fs/item  eta %.0f min  last finish=%s ctok=%s" %
              (len(done) + n, len(rows), el / n, (len(rows) - len(done) - n) * el / n / 60, rec["finish"], rec.get("ctok")), flush=True)

print("DONE %d generated in %.1f min" % (n, (time.time() - t0) / 60), flush=True)
