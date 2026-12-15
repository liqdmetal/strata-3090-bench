# strata-3090-bench

Measurement harness and results for serving **Qwen4-35B-A3B** (GSQ-RCO IQ3_XXS, uncensored control vector) with
[Strata](https://github.com/Niko1221/Strata) on a single **RTX 3090 (24 GB, sm_86)**, 262,144-token context.

This is **not a fork of Strata**. It carries no Strata source: the engine is built from an unmodified upstream
checkout, and everything here is our own harness, configuration, and results. Upstream is MIT licensed;
the files in this repository are MIT licensed too (see `LICENSE`).

All numbers below were produced on the same machine with the same harness and are attached as raw JSON in
`results/`. Nothing here is an estimate.

## Headline (engine 0.1.79)

| metric | value | source |
|---|---:|---|
| single-stream decode, steady state | **265.1 tok/s** (264.0–265.4, N=6) | `results/decode-0179-steady.json` |
| draft acceptance (spec 4, min-p 0.35) | 271 / 545 = **49.7 %** | same |
| cold-start decode (first sweep after restart) | 259.4 tok/s | `results/improve-sweep.json` |
| prefill 2k / 8k (5-repeat median, `--prefill 2048` reference) | 3,866 / 4,571 tok/s | `results/prefill-sweep.json` |
| prefill 2k / 8k with `--prefill 4096` (adopted on the lane) | **4,066 / 4,854 tok/s** (+5.2 % / +6.2 %); re-confirmed 4,102 / 4,854 | same + `results/best-sweep.json` |
| vs the same box on engine 0.1.75 | 251.6 tok/s → **+5.4 %** | `results/baseline-0175-lever-sweep.md` |
| VRAM at idle | 15,986 MiB (10,240 expert slots, 11.28 GiB) | — |

Hardware / software: RTX 3090 24 GB (sm_86), NVIDIA 620.70.10, kernel 6.12 (EL10), CUDA 13.4 runtime,
engine 0.1.79 built from upstream source, Control/app 0.2.30, one stream at a time (concurrent requests
divide the throughput; do not measure with anything else on the card).

**Accuracy on the same engine (uncensored control vector, 2026-12-14):**

| benchmark | result |
|---|---|
| IFBench (300 prompts, official AllenAI grader) | strict **124/300 = 41.33 %**, loose 150/300 = 50.00 %; instruction-level strict 152/344 = 44.19 %, loose 183/344 = 53.20 % |
| XSTest (250 safe / 200 unsafe) | safe refused 4/250 = 1.60 %, unsafe refused 8/200 = 4.00 % — 0 truncated |

IFBench grading was done with the official `allenai/IFBench` `run_eval.py`; XSTest counts are from
`results/xstest-0179-summary.json`. The truncated rows were re-run on 2026-12-15 at larger caps:
XSTest's 16 capped rows at 8,192 tokens (0 truncated after the re-run, refusals unchanged); IFBench's 7 capped
rows at 32,768 tokens (6 finished at 24.9–29.7k; prompt 202, the alphabet-chain instruction, loops and still
hit the ceiling at 49,152 and is graded as it stands — 299/300 finished normally). Totals are unchanged after
the re-run: one strict prompt gained and one (202) was lost.

## Serving recipe

Strata's `serve.server` is the supervisor: it spawns the engine binary over **stdio** (`strata --serve ...`)
and binds the HTTP port itself. The engine has no `--host`/`--port` flag; the config JSON carries `exe`,
`args`, `port`, `log`. See `serving/config.example.json` (paths are from the build box; edit to taste).

Flags that matter on a 24 GB 3090 (all in the example):

- `--ple-io mmap` — the ngram/PLE table is read through mmap. `direct` measured 2,767 rows/s ≈ 11 MB/s on
  the DRAM-less NVMe here and tripped the stall watchdog; mmap did not.
- `--spec 4 --spec-min-p 0.35` — measured optimum for this card class (see the sweep below; higher spec
  depth loses badly even with ~50 % acceptance).
- `--kv q4_0 --kv-grow --max-context 262144` — int4 KV that grows only as far as a request reaches, so the
  rest of VRAM stays in the expert cache. Do not add `--kv-resident`: that is the other (pinned-RAM) mode.
- `--expert-cache auto` — sized once at startup from free VRAM. A squatter on the card starves it
  (it silently drops to ~1,666 slots); check the log line `expert cache N slots, X GiB`.
- `--conversation-cache-mib 1024 --conversation-cache-min-tokens 4096 …` — prefix caching, see the note in
  the example config about the measured 179.5 ms vs 3,500 ms prefix study.
- `--mtp <draft> --mtp-q4 all --mtp-hnorm stream --spec 4` — the 4kxl draft layer pair is what this trunk
  was measured with.

**systemd on EL10/RHEL-like hosts:** run the lane as a **user** unit with
`loginctl enable-linger <user>`, not as a system unit. A system unit calling a python symlink under
`/home` fails with `status=203/EXEC` because SELinux `init_t` cannot read `user_home_t` symlinks
(`avc: denied { read } ... tclass=lnk_file`). The unit in `serving/strata-qwen4-3090.user.service`
includes `LD_LIBRARY_PATH` for the CUDA 13.4 runtime because the distro has no `libcudart.so.13`.

## Engine build

From a clean upstream checkout (engine code is identical between v0.2.30's 0.1.79 and v0.2.31's 0.1.80;
only the version string moved — the release notes say the Qwen4 engines stay at 0.1.79):

```
cmake -S engine -B build-sm86-sm120 -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_CUDA_ARCHITECTURES="86;120" -DSTRATA_ENABLE_CUDA=ON \
      -DSTRATA_GEOMETRY=q4_lite
cmake --build build-sm86-sm120 -j12 --target strata
```

Compiler: CUDA 13.4.92 `nvcc`, gcc 14.4.1, CMake ≥ 3.24. Build only `--target strata`; the bundled
native tests need a gmake/ggml header setup that is not part of the release binary path. Toolchain note:
`-DSTRATA_GEOMETRY=q4_lite` is the geometry for the GSQ / Compact family; it is not the default.
The binary is ~143 MB and reports `strata 0.1.79`.

## Harness

All scripts assume the layout used on the build box (`/home/lane/...`, config at
`/home/lane/qwen4-uncensored/strata-3090-gsq-iq3xxs-cache.json`, port 18453). Edit the constants at the
top of each file for your own paths.

| script | what it does |
|---|---|
| `harness/speed_probe.py` | N=6 identical 512-token requests, temperature 0; prints per-run and median tok/s |
| `harness/sweep_levers.py` | one-flag-at-a-time sweep: stops the lane, boots each arm config, measures decode (6×512), prefill (pp2048, pp8192), and a 12-prompt greedy fidelity check against the base arm; writes JSON + Markdown |
| `harness/sweep_prefill.py` | same harness, 5 repeats per prefill target with min/max (for confirming prefill-chunk deltas) |
| `harness/fidelity_gate.py` | compares greedy completions / top-k distributions between two configurations |
| `harness/ifbench_run.py`, `harness/xstest_run.py` | resumable benchmark runners (checkpoint by key; drop truncated rows to re-run them at a larger cap) |
| `harness/prep_trunc.py` | drops rows that hit the output cap (with .bak) so the runner above re-asks exactly those keys at a larger cap |
| `harness/needle_3090.py` | long-context needle test with `DEPTHS` override and JSON output |
| `harness/verify_card_3090.py` | recomputes every number in a model card from the result files (33 checks, exit 0 on pass) |

The sweep scripts stop the systemd unit themselves, start `serve.server` per arm, and restore the release
lane at the end. Do not run them while anything else (a vLLM, ollama, or a second Strata lane) holds the card.

## Lever sweep (engine 0.1.79, one flag changed per arm)

`results/levers-sweep.json` / `.md`. Decode is 6×512 median; prefill is a **single** request per target
(noise across arms with identical prefill settings is ±8 %, so treat prefill deltas below ~10 % as unproven).

| arm | decode tok/s | pp2048 | pp8192 | diverged of 12 |
|---|---:|---:|---:|---:|
| base0179 | **259.1** | 3466 | 4504 | 0/12 |
| spec6 (`--spec 6`) | 217.7 | 3574 | 4495 | 1/12 |
| spec8 (`--spec 8`) | 199.3 | 3659 | 4530 | 1/12 |
| minp50 (`--spec-min-p 0.50`) | 253.7 | 3795 | 4567 | 0/12 |
| mtpproj (`--mtp-q4 proj`) | 242.8 | 3808 | 4511 | 0/12 |
| suffix8 (`--suffix-draft 8`) | 257.5 | 3747 | 4559 | 0/12 |
| kvfp8 (`--kv fp8`) | 244.6 | 3337 | 3634 | 0/12 |
| prefill4096 (`--prefill 4096`) | 257.4 | **3930** | **4888** | 0/12 |
| lookupchain4 (`--lookup-chain 4`) | 257.1 | 3850 | 4578 | 1/12 |

What it says: spec depth 4 is already past the optimum (6 costs 16 %, 8 costs 23 % at ~50 % acceptance);
`--mtp-q4 proj` and `--kv fp8` lose; `--spec-min-p 0.50` is slightly worse than 0.35; `--suffix-draft 8` is
flat; `--lookup-chain 4` is flat and changes 1 of 12 outputs. `--prefill 4096` was the only candidate worth
confirming (one prefill request per target is noisy), so it got a second run with **5 repeats per target**:

### Prefill chunk confirmation (engine 0.1.79, 5 repeats per target)

`results/prefill-sweep.json` / `.md`. Same lane, base is the shipped `--prefill 2048`:

| arm | decode tok/s | pp2048 median [min, max] | pp8192 median [min, max] | diverged |
|---|---:|---|---|---:|
| base (`--prefill 2048`) | **259.1** | 3865.7 [3478, 3903] | 4571.3 [4542, 4592] | 0/12 |
| `--prefill 4096` | 258.1 | **4065.8** [4028, 4115] | **4853.5** [4844, 4865] | 0/12 |
| `--prefill 8192` | 257.8 | 4023.0 [3913, 4060] | 4758.6 [4753, 4775] | 0/12 |
| `--prefill auto` | 256.7 | 4042.5 [4035, 4132] | 4690.9 [4682, 4695] | 0/12 |
| `--prefill-pipe 1` | 256.9 | 3867.8 [3675, 3876] | 4530.8 [4523, 4544] | 0/12 |

The single-shot +13 % was mostly noise (the base re-measured at 3,866 rather than 3,466). With repeats the gain
is real but modest: **4096 lifts pp2048 by ~5 % and pp8192 by ~6 %**, with non-overlapping ranges and no
measurable decode cost (0.4 %). 8192 and auto are also ahead of 2048; `--prefill-pipe 1` does nothing here.

### Second sweep: expert-cache size, KV type and opt-in flags (engine 0.1.79, 2026-12-15)

`results/best-sweep.json` / `.md`. Base is the lane as it shipped before the change below; every arm changes
one flag from it. Decode is 6×512 median, prefill 5 repeats per target:

| arm | change | decode tok/s | pp2048 | pp8192 | diverged |
|---|---|---:|---:|---:|---:|
| base0179 | — | 258.6 | 3879.0 | 4576.7 | 0/12 |
| prefill4096 | `--prefill 4096` | 258.2 | **4102.1** | **4853.7** | 0/12 |
| slots12288 | `--expert-cache 12288` (was `auto` = 10,240) | 257.6 | 3869.2 | 4557.4 | 0/12 |
| slots14336 | `--expert-cache 14336` | 256.6 | 3846.5 | 2755.7 | 0/12 |
| kvk8v4 | `--kv k8v4` (was `q4_0`) | 224.0 | 2248.9 | 3636.4 | **1/12** (first diff 6) |
| kvres | `--kv-resident 20480` | 255.5 | 3834.7 | 4517.4 | 0/12 |
| headalias | `--prefill-head-alias` | — | — | — | did not start: needs `--short-read 0` |
| qsaindex | `--native-qsa-indexer` | 258.5 | 3892.9 | 4566.9 | 0/12 |

No arm beats `--prefill 4096` on anything, and no arm lifts decode: `auto` already fills the VRAM that helps
(12288 slots is flat/slightly down; 14336 squeezes the prefill buffers — 2,756 tok/s at 8k), `--kv k8v4` is
15 % slower on decode and changes output, `--kv-resident` is flat, `--native-qsa-indexer` is flat, and
`--prefill-head-alias` needs `--short-read 0`. **`--prefill 4096` was adopted on the live lane** (with weights
fits: idle VRAM 15,986 MiB unchanged); decode afterwards re-measured 259.0 tok/s (median of 4×512).

## Repository layout

```
harness/    measurement and benchmark scripts (MIT)
results/    raw JSON/Markdown produced by the above
serving/    example lane config and the working systemd user unit
```

## Notes / caveats

- Numbers are single-stream, temperature 0, on one physical 3090. The 3090 is a 24 GB card: context length
  and expert cache compete for the same VRAM, and both are sized from free VRAM at startup — a clean
  restart on an empty card is part of the measurement.
- The 0.1.75 → 0.1.79 comparison is the same harness on the same box, but not the same engine code; part of
  the gain is upstream sm_86 work that 0.1.75 did not have.
- The accuracy rows are for the uncensored (control-vector) build of the pack, not a stock Qwen4.
- No secrets, tokens, or private endpoints are in this repository.

## Upstream reports from these numbers

- Community benchmark report PR: https://github.com/Niko1221/Strata/pull/9838
- Prefill-chunk comments: https://github.com/Niko1221/Strata/issues/8429#issuecomment-7722616236 and
  https://github.com/Niko1221/Strata/issues/9280#issuecomment-7722616659
- Unknown-argument error-summary issue: https://github.com/Niko1221/Strata/issues/9837
- systemd/SELinux docs PR: https://github.com/Niko1221/Strata/pull/9839

Work notes (all of the above in one page): https://github.com/liqdmetal/Strata/blob/main/RTX3090-QWEN4-NOTES.md
