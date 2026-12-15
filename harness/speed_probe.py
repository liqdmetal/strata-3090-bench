#!/usr/bin/env python3
"""Single-stream decode probe: median of N identical requests at a fixed prompt and token cap.

Also pulls the engine's own draft-acceptance numbers from the proxy log line if LOG is set, so a spec
depth is judged on earned tokens per second, not on a setting name.

Env: URL, N, MT, LOG
"""
import json
import os
import re
import subprocess
import statistics
import time
import urllib.request

URL = os.environ.get("URL", "http://127.0.0.1:18453/v1/chat/completions")
N = int(os.environ.get("N", "3"))
MT = int(os.environ.get("MT", "512"))
LOG = os.environ.get("LOG", "/home/lane/qwen4-uncensored/serve-gsq-iq3.log")
PROMPT = "Write a plain paragraph about why thermostats overshoot their set point."

def ask():
    body = {"model": "default", "messages": [{"role": "user", "content": PROMPT}],
            "max_tokens": MT, "temperature": 0.0}
    req = urllib.request.Request(URL, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=1800) as r:
        d = json.loads(r.read())
    el = time.time() - t0
    u = d.get("usage") or {}
    ct = u.get("completion_tokens") or 0
    return el, (u.get("prompt_tokens") or 0), ct, ct / max(el, 1e-9)

rates = []
for i in range(N):
    el, pt, ct, rate = ask()
    rates.append(rate)
    print("run %d: %5.1f s  prompt %3d  gen %3d  %.1f tok/s" % (i + 1, el, pt, ct, rate), flush=True)
print("MEDIAN %.1f tok/s  (min %.1f, max %.1f)" % (statistics.median(rates), min(rates), max(rates)))

if LOG and os.path.exists(LOG):
    try:
        tail = subprocess.run(["tail", "-40", LOG], capture_output=True, text=True).stdout
        acc = re.findall(r"drafts accepted (\d+) of (\d+)", tail)
        gen = re.findall(r"generated in \d+ ms \(([\d.]+) tok/s\)", tail)
        if acc:
            a = sum(int(x) for x, _ in acc)
            b = sum(int(y) for _, y in acc)
            print("engine: drafts accepted %d/%d = %.0f%% over last %d windows" % (a, b, 100.0 * a / max(b, 1), len(acc)))
        if gen:
            print("engine: reported %s tok/s (last %d requests)" % (", ".join(gen[-3:]), len(gen)))
    except Exception as exc:
        print("log read failed:", exc)
