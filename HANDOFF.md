# Handoff: rolling diffusion forcing for real-time robot control

Written 2026-12-25. This file is enough to continue the work on another machine. `RESULTS.md` has every
number and table; this file says what exists, how to rebuild it, what is unresolved and what to do next.

Plan (claims C1..C31, gates, kill criteria): https://claude.ai/artifact/HxCKwgY8N489Bp4TDVQHZK
Replay page for the toy rollouts: https://claude.ai/artifact/C87tFuuiRcSAHzbeGV79mo (private to the owner)

## Start here on a new machine

Needs Linux, an NVIDIA GPU, and [uv](https://docs.astral.sh/uv/). A 24 GB card is far more than the toys
need (the model is 4.8M parameters).

```bash
./setup.sh              # .venv: Python 3.12, torch, numpy, pandas, pyarrow, scipy, huggingface_hub
./reproduce.sh quick    # 4k-step model + small eval, checks the install end to end
./reproduce.sh stage0   # rebuilds every Stage 0 number in RESULTS.md (about 1.5-2 h on the Thor)
./reproduce.sh audit    # downloads 4.7 GB of open datasets, reruns the asynchrony audit (C27)
./reproduce.sh profile  # encoder + denoiser latency on this GPU (C25)
./setup.sh --aloha      # adds .venv311b for the ALOHA sim scripted demos (Stage 1 prep)
```

What is **not** in git and has to be rebuilt: checkpoints (`runs/*.pt`), run logs and JSONL (`runs/`),
downloaded datasets (`data/hf/`), ALOHA demo files (`data/*.npz`), the replay page's `artifact/data.json`
(`scripts/export_replays.py` regenerates it). `setup.sh`, `reproduce.sh` and this file were written at
handoff and were syntax-checked but **not run end to end**; the commands inside them are the ones that
produced the results, copied from `scripts/queue_day1.sh` and the session history.

Things that will bite:
- The scripts hard-code `dev = "cuda"` (`scripts/s0_eval.py`). No CPU path.
- Training uses bf16 autocast. On the Thor it was 2.5x faster than fp32; untested elsewhere.
- Seeds are fixed, but results were only produced on one machine (Jetson AGX Thor, torch 2.16.0+cu132).
  Expect the same conclusions, not bit-identical numbers.
- `scripts/s0_tmaze.py` does not save its models; `scripts/export_replays.py` retrains them.
- ALOHA scripted demos are valid only under MuJoCo 2.3.7 + dm_control 1.0.14 (`.venv311b`), and need
  `MUJOCO_GL=egl`.
- Downloaded datasets are untrusted input: read them with `python -I` as `reproduce.sh` does.
- Commits to this repo use `mukilankarthikeyan357@gmail.com` (set per repo:
  `git config user.email mukilankarthikeyan357@gmail.com`).

## What the project is

One transformer trained on the joint distribution of future observations and both arms' actions, with an
independent noise level per token (diffusion forcing). At run time a **rolling wedge** keeps near-future
tokens almost clean and far-future tokens noisy, so one network call per control step yields the next
action. A **surprise watchdog** compares the predicted next observation with the real one and re-noises
the plan when they disagree.

| Path | What it is |
|---|---|
| `rw/model.py` | `DFModel`, noise schedule, `wedge_levels`, training-time level sampling, `train()` |
| `rw/control.py` | `Wedge` (rolling sampler + re-noise watchdog), `Chunked` (Diffusion-Policy-style), `rollout` |
| `rw/env.py` | TwoArm-Fork toy: two arms, obstacle, per-arm corridor, pushes / corridor jumps / glitches, scripted expert |
| `rw/tmaze.py` | Delusion T-maze: late cue, honest / cue-knowing / cue-blind experts |
| `rw/aloha.py` | ALOHA sim without the gym wrapper, scripted Transfer Cube with a near/far handover mode |
| `scripts/s0_train.py`, `s0_eval.py`, `s0_table.py` | train, closed-loop eval grid, markdown tables |
| `scripts/s0_tmaze.py` | T-maze: 5 data arms x 3 controllers x masked / clean action history |
| `scripts/s0_wamcheck.py` | open-loop quality in each query mode (forward / inverse dynamics, joint, obs-only) |
| `scripts/s0_plancheck.py` | open-loop mode-table check of sampled plans |
| `scripts/thor_profile.py` | latency of synthetic ViT encoder + denoiser at several sizes |
| `scripts/data_fetch.py`, `c27_audit.py`, `c27_summary.py` | public bimanual data download and asynchrony audit |
| `scripts/s1_aloha_demos.py` | scripted ALOHA demos in parallel |
| `scripts/export_replays.py`, `artifact/index.html` | replay page |

Controller spec strings for `s0_eval.py --arms` (semicolon-separated): `chunk1`, `chunk8`,
`wedge:g=0.3` (wedge exponent, smaller = steeper), `wedge:gL=..,gR=..,gZ=..` (per arm / observation),
`:d=7` (re-noise by 7 levels on surprise; needs `--thr`), `:oracle` (trigger from the true push time),
`:zmask`, `:mp` (mask past actions), `:eta=`.

## Where things stand

All toy results are seed 0 unless noted, 4.8M parameters, low-dimensional true state. They support
claims about the sampler's mechanics and nothing about perception or representation learning.

Holds at toy scale:
- **Innovation matching (C3).** Linear wedge 34% nominal; exponent 0.3 gives 95%, 0.2 gives 99%.
- **Reactivity limit (C4).** After a push the steep wedge drops to 11-13%.
- **Re-noising (C5).** Surprise-triggered re-noising restores 99.8% at one call per step. The
  action-only model needs an oracle trigger.
- **Delusion (C21), 3 seeds.** Cloning a cue-knowing expert gives 0% in conflict episodes. Pushes plus
  masked action history (98.7-99.3%) or cue-blind demos (99.5-99.9%) fix the policy.
- **Latency (C25).** ViT-L + 300M denoiser, 3 views: 14.5 ms p99 on the Thor, GPU otherwise idle.

Fails or unresolved:
- **Inter-arm coupling is under-learned.** At the fork, agreement is 75-76% against 88% in the demos.
  It is the network's conditional, not the sampler (see RESULTS.md, "Model check"). No trend with
  training length; stochastic sampling lifts it to 79-84%. **Gate 0's agreement test (0.9 +- 0.03) fails
  until this is fixed, and it blocks the C2 null test and the final 5-seed numbers.**
- **Asynchrony in public data (C27).** Closure offsets pass on 81 of 91 tasks, but because arms take
  turns; per-arm half-life ratio >= 2 on only 9 of 81 tasks. The second half of the threshold fails as
  written, which weakens the case for fixed per-arm schedules.
- **World-model use stays deluded** in the T-maze in all but one arm.
- **Per-arm schedules (C18)** only have a first look; no task where a shallower schedule helps an arm.
- The joint wedge without re-noising is stickier than the action-only wedge after a push: its own
  half-denoised predicted observations hold the stale plan.
- The chunked baseline (about 50%) is untuned and is not a fair Diffusion Policy comparison.

## Next steps, in order

1. **Fix the coupling fit.** Untried ideas: larger `d` / more layers; train with more weight on
   synchronized and per-type level patterns in `sample_levels`; cross-arm attention bias; check whether
   the 20k-demo set simply under-samples the minority modes; v-prediction instead of x0-prediction.
   Test with `scripts/s0_plancheck.py` and the fork-onset conditional described in RESULTS.md.
2. **Gate 0 numbers.** 5 seeds x 5000 rollouts for the main table; C1 two-sample test; C2 null test;
   reaction latency vs re-noise depth.
3. **Tune the chunked baseline** (execution horizon, receding-horizon overlap) so the comparison is fair.
4. **Stage 0.5.** Gated datasets (WorldEngine WEB-Dataset, RoboCOIN) need a Hugging Face login that has
   accepted their terms; then rerun the audit. Watchdog false-trigger rate on real logs (C31). V-JEPA
   latent caching.
5. **Stage 1.** ALOHA sim from images: write the Insertion scripted policy, add disturbances through
   `env_state`, regenerate demos in `.venv311b`, train against ACT and a tuned Diffusion Policy at
   matched data. This is the first test of the surprise signal on learned latents and the first point
   where a comparison with small VLAs means anything.

Open questions for the owner: which bimanual arm the lab has (ALOHA/ViperX, YAM, AgileX/Piper); whether
to include the gated datasets.

## Side thread, not started: calibrated curiosity for an LLM agent

Separate idea raised at the end of the session; nothing ran and no code was saved. Recorded here so the
design is not lost. It belongs in its own repo (`~/curio-cal` on the Thor has only a venv and a partial
Qwen2.5-7B-Instruct download).

Question: can an LLM agent learn to calibrate its own curiosity, and does that make it leave a slot
machine sooner? Planned test, sized for one 24 GB GPU with a 7B model in bf16:
- **Room of text machines.** Put an object (colour, shape, size) in, get one of four symbols out. Kinds:
  rule on colour, rule on shape, a hard rule (colour + shape mod 4), a 70%-reliable rule, a constant,
  and a slot machine that is uniformly random but described with hype. A second room with new names and
  symbols tests transfer.
- **World model = the LLM in context.** Prediction is the next-token distribution over the four symbols
  given the machine's log. "Several world models" = the same LLM on bootstrap subsamples of the log;
  expected learning = their disagreement, plus the LLM's own stated 0-9 expectation.
- **Realized learning** = change in leave-one-out log-likelihood of the machine's own log after the new
  observation (needs no ground truth). Keep it signed: clipping at zero pays out on noise.
- **Methods to compare.** Random; LLM prior only; surprise (-log p); absolute learning progress; signed
  learning progress; ensemble disagreement; stated expectation; and a calibrator that regresses realized
  learning on source-agnostic anticipation features and is carried into the second room.
- **Measures.** Share of pulls on the slot machine over time, held-out accuracy on learnable machines,
  and whether the calibrator leaves the second room's slot machine sooner than per-machine methods.
- Baselines to include because they can win: plain surprise beat raw learning progress in WorldLLM
  (arXiv 2506.06725). arXiv 2610.02740 (Prospective Hindsight) is the closest method for training on the
  prediction-reality gap; it does not contain the five-step propose / imagine / score / act / pay loop.
