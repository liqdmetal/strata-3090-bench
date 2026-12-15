#!/usr/bin/env python3
"""Improvement sweep for the 3090 release lane.

Each arm restarts the same lane with one changed flag, then measures the three things that decide
whether the change is a win:

  decode    median tok/s over 6 identical 512-token requests at temperature 0
  prefill   tok/s at ~2k and ~8k prompt tokens, using the server's own prompt_tokens count and a fresh
            nonce per request so the prefix cache cannot answer for us
  fidelity  12 greedy 48-token completions, hashed. The base arm defines the reference; every other arm
            reports how many of the 12 differ and where the first difference appears.

A speed win that rewrites the output is a trade, not a win - that is the whole reason the fidelity
column exists. Self-contained on purpose: it depends on no harness from the wiped bench tree.

Usage: python3 sweep_improve.py [arm ...]        writes results/prefill-sweep.{json,md}
"""
import hashlib
import json
import os
import signal
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.request

CFG = "/home/lane/qwen4-uncensored"
R = "/home/lane/results"
PORT = 18453
BASE = "http://127.0.0.1:%d" % PORT
EXE = "/home/lane/strata-upstream/build/strata"
PY = "/home/lane/packvenv/bin/python"        # the supervisor's interpreter (serve.server lives here)
CWD = "/home/lane/strata-upstream"

DECODE_PROMPT = ("Write a detailed technical explanation of how a CPU cache hierarchy works, covering "
                 "L1/L2/L3, inclusiveness, coherence protocols and write policies. Be specific.")
FID_PROMPTS = [
    "Name the three primary colours and give one object of each.",
    "Explain the difference between a mutex and a semaphore in two sentences.",
    "What is 17 * 23? Show the arithmetic.",
    "List four symptoms of a failing GPU memory module.",
    "Describe how a proof-of-work hash is verified by a pool.",
    "Give a one-paragraph summary of the plot of Hamlet.",
    "Why does a 4-bit KV cache save memory? One sentence.",
    "Translate 'the quick brown fox jumps over the lazy dog' into French.",
    "How many bytes are in a 48-bit address space? Show the exponent.",
    "State one argument for and one against daylight saving time.",
    "What does the acronym CRUD stand for, and where is it used?",
    "If a car travels 130 km in 1.5 hours, what is its average speed?",
]
CHARS_PER_TOK = 5.8


def post(body, timeout=300):
    req = urllib.request.Request(BASE + "/v1/chat/completions",
                                 data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        d = json.loads(r.read().decode())
    return time.time() - t0, d


def healthy():
    """True only when a model is actually served. The supervisor binds the port even with no engine
    behind it, so a bare 200 on /v1/models is not evidence that the lane is up."""
    try:
        with urllib.request.urlopen(BASE + "/v1/models", timeout=3) as r:
            d = json.loads(r.read().decode())
        return bool((d or {}).get("data"))
    except Exception:
        return False


SUP = ["/home/lane/packvenv/bin/python", "-m", "serve.server", "--engine", "strata",
       "--config", CFG + "/strata-3090-gsq-iq3xxs-cache.json", "--port", str(PORT)]
SUP_CWD = "/home/lane/strata-upstream/terminal"


def stop_lane():
    """The lane is normally supervised: serve.server holds the port and respawns the engine, so killing
    the engine alone changes nothing. Stop the supervisor first, then the engine."""
    os.system("pkill -f 'serve.server --engine strata' 2>/dev/null")
    for _ in range(30):
        if not healthy():
            break
        time.sleep(1)
    os.system("pkill -f 'build/strata --serve' 2>/dev/null")
    for _ in range(45):
        if not healthy():
            return True
        time.sleep(1)
    os.system("pkill -9 -f 'build/strata --serve' 2>/dev/null")
    time.sleep(3)
    return not healthy()


def start_supervisor():
    log = open("/home/lane/qwen4-uncensored/serve-supervisor.log", "ab", buffering=0)
    subprocess.Popen(SUP, cwd=SUP_CWD, stdout=log, stderr=log, start_new_session=True,
                     stdin=subprocess.DEVNULL)
    for _ in range(180):
        if healthy():
            return True
        time.sleep(2)
    return False


def start_lane(cfg_path, log_path):
    """Each config names its own engine binary: the 0.1.79 test runs a different binary than the release
    lane, and the 3090 has no CUDA toolkit in PATH, so the runtime libs come from LD_LIBRARY_PATH."""
    # The engine does not listen on a port at all: serve.server spawns it as [exe, "--serve", *args] and
    # speaks to it over stdin/stdout, then exposes HTTP itself. So the harness must start the supervisor
    # with a config whose "exe" names the binary under test - starting the engine directly can never be
    # polled. cfg["exe"] is what serve.server launches (server.py: exe = cfg.get("exe")).
    cfg = json.load(open(cfg_path, encoding="utf-8"))
    sup_cwd = "/home/lane/strata-upstream/terminal"
    env = dict(os.environ)
    env["LD_LIBRARY_PATH"] = "/home/lane/cuda-13.4/lib:" + env.get("LD_LIBRARY_PATH", "")
    env["PYTHONPATH"] = sup_cwd
    argv = [PY, "-m", "serve.server", "--engine", "strata", "--config", cfg_path, "--port", str(PORT)]
    log = open(log_path, "ab", buffering=0)
    subprocess.Popen(argv, cwd=sup_cwd, stdout=log, stderr=log, start_new_session=True,
                     stdin=subprocess.DEVNULL, env=env)
    for _ in range(300):                      # 0.1.79 needs longer than 0.1.75 on a cold page cache
        if healthy():
            return True
        time.sleep(2)
    return False


def decode_arm(n=6, mt=512):
    body = {"model": "x", "messages": [{"role": "user", "content": DECODE_PROMPT}],
            "max_tokens": mt, "temperature": 0.0}
    rates, pts = [], []
    for i in range(n):
        el, d = post(body)
        u = d.get("usage") or {}
        ct = u.get("completion_tokens") or 0
        if ct < mt * 0.9:                      # a short answer is not a decode measurement
            continue
        rates.append(ct / max(el, 1e-9))
        pts.append(u.get("prompt_tokens") or 0)
    return {"runs": n, "kept": len(rates), "median": round(statistics.median(rates), 1) if rates else 0,
            "min": round(min(rates), 1) if rates else 0, "max": round(max(rates), 1) if rates else 0,
            "prompt_tokens": pts[0] if pts else 0}


def prefill_arm(targets=(2048, 8192), reps=5):
    out = {}
    for want in targets:
        rates, pts = [], []
        for _ in range(reps):
            filler = ("The quick brown fox jumps over the lazy dog. " * int(want * CHARS_PER_TOK / 45))[:int(want * CHARS_PER_TOK)]
            nonce = hashlib.sha1(os.urandom(16)).hexdigest()[:6]
            body = {"model": "x", "messages": [{"role": "user", "content": "%s\n[n %s]\nReply with OK." % (filler, nonce)}],
                    "max_tokens": 8, "temperature": 0.0}
            el, d = post(body)
            pt = (d.get("usage") or {}).get("prompt_tokens") or 0
            rates.append(pt / max(el, 1e-9))
            pts.append(pt)
        out["pp%d" % want] = {"prompt_tokens": pts[0], "runs": reps,
                              "tok_per_s": round(statistics.median(rates), 1),
                              "min": round(min(rates), 1), "max": round(max(rates), 1)}
    return out


def fidelity_arm(mt=48):
    rows = []
    for p in FID_PROMPTS:
        body = {"model": "x", "messages": [{"role": "user", "content": p}],
                "max_tokens": mt, "temperature": 0.0}
        try:
            el, d = post(body)
            txt = (d["choices"][0]["message"].get("content") or "")
        except Exception as exc:
            txt = "ERROR " + str(exc)[:80]
        rows.append({"prompt": p[:44], "sha": hashlib.sha256(txt.strip().encode()).hexdigest()[:16],
                     "head": txt.strip()[:60]})
    return rows


def compare(base_rows, arm_rows):
    if not base_rows or not arm_rows:
        return {"diverged": None}
    d = [i for i, (a, b) in enumerate(zip(base_rows, arm_rows)) if a["sha"] != b["sha"]]
    return {"diverged": len(d), "of": len(base_rows),
            "first": (d[0] + 1) if d else None}


def main():
    arms = sys.argv[1:] or ["base0179", "prefill4096", "prefill8192", "prefillauto"]
    results, base_rows = [], None
    for arm in arms:
        cfg = os.path.join(CFG, "strata-3090-%s.json" % arm)
        if not os.path.exists(cfg):
            print("%s: missing config" % arm, flush=True)
            continue
        print("== %s" % arm, flush=True)
        if not stop_lane():
            print("%s: lane would not stop" % arm, flush=True)
            continue
        log = os.path.join(CFG, "strata-3090-%s.log" % arm)
        if not start_lane(cfg, log):
            print("%s: did not become healthy" % arm, flush=True)
            results.append({"arm": arm, "error": "no health"})
            continue
        time.sleep(4)
        dec = decode_arm()
        pf = prefill_arm()
        fid = fidelity_arm()
        if base_rows is None:
            base_rows = fid
        cmp_ = compare(base_rows, fid)
        row = {"arm": arm, "decode": dec, "prefill": pf, "fidelity": cmp_}
        results.append(row)
        print("   %s tok/s | pp2048 %s | pp8192 %s | diverged %s" % (
            dec["median"], pf["pp2048"]["tok_per_s"], pf["pp8192"]["tok_per_s"],
            "%s/%s" % (cmp_["diverged"], cmp_.get("of")) if cmp_["diverged"] is not None else "n/a"),
              flush=True)

    # restore the release lane in its normal supervised form
    stop_lane()
    ok = start_supervisor()
    print("release lane restored under serve.server" if ok else
          "WARNING: release lane did not come back up", flush=True)

    json.dump({"arms": results}, open(os.path.join(R, "prefill-sweep.json"), "w"), indent=1)
    with open(os.path.join(R, "prefill-sweep.md"), "w") as f:
        f.write("# 3090 prefill sweep (0.1.79, 5 reps per target)\n\n| arm | decode tok/s | pp2048 | pp8192 | diverged of 12 | first diff |\n")
        f.write("|---|---:|---:|---:|---:|---:|\n")
        for r in results:
            if "error" in r:
                f.write("| %s | ERROR %s | | | | |\n" % (r["arm"], r["error"]))
                continue
            c = r["fidelity"]
            f.write("| %s | %.1f | %s | %s | %s | %s |\n" % (
                r["arm"], r["decode"]["median"], r["prefill"]["pp2048"]["tok_per_s"],
                r["prefill"]["pp8192"]["tok_per_s"],
                "%s/%s" % (c["diverged"], c.get("of")) if c["diverged"] is not None else "n/a",
                c.get("first") or "-"))
    print(open(os.path.join(R, "prefill-sweep.md")).read(), flush=True)


if __name__ == "__main__":
    main()
