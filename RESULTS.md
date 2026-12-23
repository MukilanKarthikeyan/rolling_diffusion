# Results log

Plan: https://claude.ai/artifact/HxCKwgY8N489Bp4TDVQHZK. Newest entries first. Numbers are from the
Jetson Thor unless noted. A claim ID (C1..C31) refers to the plan's assumption ledger.

## 2026-12-23 — Stage 0 / 0.5, day 1

### Setup
- Repo `~/rolling-wedge`; `.venv` (Python 3.12, torch 2.16 cu132) for the toys; `.venv311` (uv, Python 3.11)
  has gym-aloha working with `MUJOCO_GL=egl` on the Thor: 14.5 ms per step with a 480x640 render, object
  poses readable from `env.unwrapped._env.physics.data.qpos[16:]`. The labmaze build problem did not occur.
- Thor training speed: the 4.76M-parameter toy transformer runs ~19 steps/s at batch 256 with bf16
  autocast (fp32 is 2.5x slower). The GPU is memory-bandwidth bound: layer norm, adds and copies cost
  as much as the matmuls. Two jobs at once halve each other's speed.

### C21 delusion T-maze (seed 0; 3-seed table further down) — `scripts/s0_tmaze.py`
Cue is hidden until 6 steps in, then visible. Success = ends on the cued side. 2,000 test episodes.
`conflict` = episodes where the policy's own early lean contradicts the cue.

| Training data | Controller | Past actions | Success % | Success in conflict % | WM delusion index |
|---|---|---|---|---|---|
| Markov expert (cue-blind until reveal) | replan every step (16 NFE) | clean | 99.3 | 96.7 | 0.02 |
| Markov expert | wedge, 1 NFE | clean | 48.7 | 13.6 | 0.03 |
| Markov expert | wedge + surprise re-noise, 1 NFE | clean | 98.8 | 95.2 | 0.08 |
| Privileged expert (leans toward the cue early) | replan every step | clean | 50.5 | 0.0 | 0.81 |
| Privileged expert | replan every step | masked | 49.1 | 0.0 | 0.80 |
| Privileged expert | wedge + surprise re-noise | masked | 49.0 | 0.1 | 0.94 |
| Privileged + pushes in 50% of demos | replan every step | clean | 71.4 | 43.0 | 0.75 |
| Privileged + pushes | replan every step | masked | 99.2 | 99.2 | 0.83 |
| Privileged + pushes | wedge + surprise re-noise | clean | 63.1 | 30.4 | 0.93 |
| Privileged + pushes | wedge + surprise re-noise | masked | 97.7 | 98.6 | 0.96 |
| Privileged + 50% cue-blind demos | replan every step | clean | 99.2 | 99.2 | 0.57 |
| Privileged + 50% cue-blind demos | wedge + surprise re-noise | clean | 99.4 | 99.5 | 0.55 |
| Privileged + pushes + cue-blind | replan every step | masked | 99.7 | 99.7 | 0.11 |
| Privileged + pushes + cue-blind | wedge + surprise re-noise | masked | 99.8 | 99.9 | 0.47 |

- The delusion gap is real and total: cloned from a privileged expert, the policy never follows the
  revealed cue when it contradicts its own lean (0% in conflict). The surprise watchdog fires 9 times per
  episode and does not help, because the model, not the sampler, is wrong.
- Policy use is fixable (C21 pass at toy scale, one seed): perturbation data plus masked action history
  closes a 50-point gap to under 2 points; so does mixing in cue-blind demonstrations. Perturbation data
  alone, with clean action history, closes less than half of it.
- World-model use stays deluded: the cue the model predicts just before the reveal follows its own lean
  (index 0.5-0.96; 0 is correct) in every arm except pushes + cue-blind data + masked history with the
  replanning sampler (0.11). This supports dropping the in-model critic / world-model-as-evaluator uses
  unless on-policy data is in the mix.
- Separate finding (C4): with an honest (Markov) expert the plain wedge still gets 49%: it commits to a
  side before the cue appears and cannot switch. Surprise-triggered uniform re-noising (+11 levels, 0.7
  firings per episode, still 1 NFE per step) restores 98.8%.

### C27 asynchrony in public bimanual data (open sets only) — `scripts/c27_audit.py`, `runs/c27/`
MolmoAct2-BimanualYAM (32,232 episodes, 649 h, 34 tasks), RSS 2026 challenge phases 1-2, ALOHA static,
mobile and sim. WorldEngine WEB-Dataset and all RoboCOIN repos are gated on Hugging Face and need a
login that has accepted their terms; they are not analysed yet.

| Family | Tasks | Episodes | Hours | Closure offset > 0.3 s in ≥ 30% of episodes | One arm holds while other moves ≥ 20% of time | Median share of time both arms move | Per-arm half-life ratio ≥ 2 |
|---|---|---|---|---|---|---|---|
| MolmoAct2-YAM | 34 | 32,232 | 649 | 34 | 20 | 0.19 | 1 of 33 |
| RSS 2026 phase 1 | 9 | 3,205 | 41 | 9 | 5 | 0.28 | 0 of 9 |
| RSS 2026 phase 2 | 23 | 808 | 19 | 23 | 11 | 0.23 | 2 of 22 |
| ALOHA static | 15 | 840 | 3 | 11 | 14 | 0.92 | 3 of 10 |
| ALOHA mobile | 6 | 278 | 3 | 3 | 5 | 0.94 | 3 of 5 |
| ALOHA sim | 4 | 200 | 0.5 | 1 | 4 | 0.75 | 0 of 2 |

- First half of the C27 threshold passes easily: closure offsets exceed one chunk in at least 30% of
  episodes on 81 of 91 tasks. But the median offset is 2.5-54 s on YAM tasks: most of this is sequential
  one-arm-at-a-time work (one arm moving 63% of the time, both 19%), not overlapping commitment.
- Second half fails as written: per-arm innovation half-lives (ridge predictor of each arm's action from
  state and last action) differ by 2x or more on only 9 of 81 tasks (median ratio 1.3; both arms about 3 s).
  At the 0.5 s lookahead of the wedge the linear residual is under 10% of action variance for both arms.
- Time-local asymmetry exists: on YAM one arm's 0.5 s residual is more than 2x the other's 35% of the
  time (17-18% on the RSS sets). Reading: arm roles alternate within a task, so a fixed per-arm schedule
  has little to gain on this data; a per-arm schedule would have to follow the task phase.
- Hold-and-act (one gripper closed while the other arm moves, the T1 structure) is common on ALOHA
  static (14 of 15 tasks) and on 20 of 34 YAM tasks (plates 0.61, folding 0.45-0.53, cables 0.52).
- Caveats: linear predictor only; gripper-closure events only (no contact or effort); the half-life is
  censored for 10 tasks; action leads state by 0.06-0.10 s in all real sets (real commands, not
  state-derived).

### Stage 0 TwoArm-Fork (in progress) — `rw/env.py`, `scripts/s0_*.py`
- Environment and scripted demonstrator done: expert succeeds 99.8% nominal and 99.8-99.96% under push,
  object-jump and glitch conditions; nominal mode table LL/LR/RL/RR = .645/.057/.049/.249 (target
  .65/.05/.05/.25).
- First joint model (uniform noise levels, 20k steps, pre-fix action noise): replanning every step 98%;
  rolling wedge 11% with the linear wedge, 29% / 73% / 96% as the wedge is steepened (exponent 0.7 / 0.5
  / 0.3). This is the innovation-matching effect (C3): near-clean head tokens cannot absorb the process
  noise the corridor has to correct.
- 40k-step model: steep wedge 94-95% nominal but 11-15% after a push across the midline (collides with
  the obstacle following the stale plan): the reactivity limit (C4), stronger than in the pilot.
- Model check (corrected). I first read the 68-77% inter-arm agreement as a sampler problem and tried a
  noise-level shift; that was a wrong turn. The demos contain pushes that flip an arm's side, so a plan
  sampled at t = 0 should match the push-inclusive mix (agreement 0.725), and it does: mode-table TV
  0.045 (shift 6, 20k steps) and 0.064 (uniform levels, 40k steps) against that reference.
- Real residual: at the step where both arms pick a side, with a clean history, the truth is 0.88
  agreement; the model gives 0.75-0.76. It is the network's conditional, not the sampler: with the left
  arm's first lateral action given clean, it predicts P(right arm same side) 0.82-0.86 where the truth is
  0.93, and 0.31-0.51 where the truth is 0.17. Letting one arm lead the other in noise level (up to fully
  sequential) does not change it; fully stochastic sampling lifts it to 0.79-0.84. Longer training showed
  no trend (8k, 20k, 40k steps). Gate 0's agreement test (0.9 +- 0.03) will fail until this is fixed.
- `shift` (more levels at high noise) and `eta` (stochastic sampling) remain as options; default off.

### Stage 1 prep: ALOHA sim on the Thor — `rw/aloha.py`, `scripts/s1_aloha_demos.py`
- State-only scripted Transfer Cube demos with a known mode variable (handover near/far, P(far) = 0.7):
  96 of 96 succeed in both modes, cube held at the end, 480 episodes in about 15 s on 12 cores.
- This needs `.venv311b` (mujoco 2.3.7, dm_control 1.0.14, the versions ACT used). Under mujoco 3.8.1
  (`.venv311`) the end-effector env's mocap weld is soft and the handover drops the cube; closed-loop
  evaluation should use the same 2.3.7 environment for consistency. Insertion script not written yet.

### Day-1 queue results (40k-step models, seed 0, 2000 rollouts per cell, phi 0 and 16 averaged)

Full tables: `.venv/bin/python scripts/s0_table.py` on `runs/s0_eval.jsonl`.

**TwoArm-Fork, both-arm success %** (1 call per step unless noted; watchdog threshold 0.5)

| arm | model | nominal | pushL | pushR | jumpR | glitchL |
|---|---|---|---|---|---|---|
| replan every step (16 calls) | joint | 99.9 | – | 100.0 | – | – |
| replan every step (16 calls) | action-only | 99.0 | – | 99.5 | – | – |
| chunked, 8 executed (2 calls/step) | joint | 49.8 | 49.5 | 51.4 | 44.7 | 48.8 |
| chunked, 8 executed | action-only | 33.3 | 34.9 | 33.9 | 23.4 | 31.9 |
| wedge, exponent 1 (linear) | joint | 34.2 | 5.7 | 7.3 | 3.0 | 32.9 |
| wedge 0.5 | joint | 84.5 | 12.7 | 14.6 | 40.9 | 84.5 |
| wedge 0.3 | joint | 95.0 | 10.7 | 12.8 | 86.4 | 95.2 |
| wedge 0.3 | action-only | 97.1 | 40.4 | 51.3 | 95.6 | 96.3 |
| wedge 0.2 | joint | 99.2 | 34.3 | 41.0 | 97.9 | 99.0 |
| wedge 0.2 | action-only | 98.7 | 85.4 | 86.4 | 97.2 | 98.6 |
| wedge 0.3, future obs tokens masked | joint | 97.9 | 45.3 | 40.3 | 97.5 | 97.9 |
| wedge 0.3 + surprise re-noise, 7 levels | joint | 99.7 | 99.8 | 99.8 | 99.7 | 99.6 |
| wedge 0.3 + surprise re-noise, 11 levels | joint | 99.4 | 99.8 | 99.9 | 99.6 | 99.7 |
| wedge 0.3 + oracle-triggered re-noise, 7 levels | action-only | 96.8 | 98.9 | 98.9 | 95.3 | 97.0 |

- C5 at toy scale: the joint model's own prediction error is enough to trigger re-noising; it recovers
  pushes from 11-13% to 99.8% at one call per step and also lifts nominal and glitch conditions
  (no false-trigger cost visible; spurious switches 0.00%). The action-only model has no surprise signal
  and needs an oracle trigger to get the same recovery.
- Without re-noising the joint wedge is *stickier* than the action-only wedge after a push (11-13% vs
  40-51% at exponent 0.3). Masking the joint model's future observation tokens removes the gap
  (40-45%): the partially denoised predicted observations hold the plan to the stale mode.
- The chunked baseline is weak here because the corridor needs per-step correction; it is not a tuned
  Diffusion Policy baseline (no receding-horizon tuning beyond 8 of 16).
- Inter-arm agreement stays 71-82% in every arm (target 90%); see the model-fit residual above.

**T-maze (C21), 3 seeds x 2000 episodes, mean ± sd over seeds**: success % / success % in conflict episodes

| demos | replan every step | wedge 0.5 | wedge + re-noise | world-model delusion index |
|---|---|---|---|---|
| Markov expert | 99.5±0.2 / 98.1 | 50.2±1.2 / 13.5 | 99.4±0.5 / 97.7 | 0.02 |
| privileged expert | 50.0±0.4 / 0.0 | 49.9±0.6 / 0.0 | 49.5±0.6 / 0.0 (9 triggers/ep) | 0.89-0.95 |
| priv + pushes, clean history | 65.2±10.8 / 31.2 | 51.1±1.8 / 2.6 | 64.0±11.7 / 30.0 | 0.86-0.92 |
| priv + pushes, masked history | 99.3±0.3 / 99.2 | 53.6±1.6 / 8.7 | 98.7±0.7 / 98.8 | 0.83-0.94 |
| priv + 50% cue-blind | 99.5±0.2 / 99.4 | 59.9±4.1 / 41.6 | 99.7±0.2 / 99.7 | 0.47-0.53 |
| priv + pushes + cue-blind | 99.9±0.1 / 99.9 | 66.3±8.0 / 49.9 | 99.9±0.1 / 100.0 | 0.43-0.51 (0.13 chunk1 + masked) |

- The seed-0 conclusions hold over three seeds. Pushes with clean action history are seed-dependent
  (sd 11 points); pushes with masked history, or cue-blind demos, are reliable.
- The world-model slice is still deluded in every arm except replan-every-step with masked history on
  the push + blind data.

**Thor latency (C25)** — `scripts/thor_profile.py`, fp16, batch 1, synthetic ViT encoder + DF denoiser,
128 denoiser tokens, MAXN, ms per control step (encoder + one denoiser call), CUDA-synchronised

| encoder | denoiser | views | eager p50 / p99 | compiled p50 / p99 | GPU W |
|---|---|---|---|---|---|
| ViT-S | 20M | 3 | 3.5 / 3.7 | 1.9 / 2.0 | 26-29 |
| ViT-B | 100M | 3 | 5.7 / 6.1 | 4.2 / 4.4 | 42-45 |
| ViT-L | 100M | 1 | 7.4 / 8.0 | 6.2 / 6.5 | 36-37 |
| ViT-L | 100M | 3 | 12.1 / 12.6 | 11.9 / 12.3 | 53-54 |
| ViT-L | 300M | 3 | 14.2 / 14.8 | 14.0 / 14.5 | 51-52 |

- Denoiser alone (128 tokens, compiled): 0.6 / 1.7 / 4.1 ms for 20M / 100M / 300M; token count 64-256
  changes it by under 20%. ViT-L at 3 views is the dominant cost (10.2 ms; compile did not help it and
  hit the recompile limit on changing view counts).
- Every tested pipeline is under 15 ms p99, so one call per step fits a 50 Hz loop (20 ms) with the GPU
  otherwise idle. Not measured: camera capture and preprocessing, a real V-JEPA checkpoint (the encoder
  here is a same-size random ViT), contention from other GPU jobs (training alongside halves speed), and
  the 16-call replan baseline (16x the denoiser, i.e. 27 ms at 100M — over budget at 50 Hz).

### Per-arm (heterogeneous) wedge schedules (C18 first look) — `runs/s0_het.jsonl`, `runs/s0_het2.jsonl`

Seed 0, 2000 rollouts per cell, no re-noising; both-arm success %, phi 0 / 16. L, R, Z are the wedge
exponents for the left arm, right arm and observation tokens (smaller = steeper = more reactive).

| model | L / R / Z | nominal | pushR | jumpR |
|---|---|---|---|---|
| action-only | 0.3 / 0.3 | 96.9 / 96.5 | 53.1 / 46.8 | 95.3 / 95.9 |
| action-only | 0.3 / 0.2 | 97.9 / 98.1 | 86.4 / 85.0 | 96.3 / 98.2 |
| action-only | 0.2 / 0.3 | 97.6 / 98.4 | 52.4 / 46.9 | 95.3 / 96.3 |
| action-only | 0.5 / 0.2 | 92.5 / 90.6 | 81.1 / 77.3 | 89.9 / 90.2 |
| action-only | 0.2 / 0.5 | 88.5 / 90.2 | 21.6 / 23.5 | 61.7 / 67.5 |
| joint | 0.3 / 0.3 / 0.3 | 95.3 / 94.2 | 10.9 / 13.0 | 85.5 / 86.8 |
| joint | 0.3 / 0.2 / 0.3 | 97.4 / 95.8 | 14.9 / 17.0 | 89.0 / 90.0 |
| joint | 0.3 / 0.2 / 0.2 | 97.9 / 97.6 | 35.5 / 46.1 | 97.7 / 96.6 |
| joint | 0.5 / 0.2 / 0.2 | 94.3 / 94.2 | 33.1 / 43.3 | 93.5 / 92.9 |
| joint | 0.2 / 0.5 / 0.2 | 93.0 / 95.5 | 18.0 / 21.7 | 85.1 / 89.4 |

- Mixed per-arm schedules run without breaking the other arm: each arm's success tracks its own
  exponent (action-only 0.3 / 0.2 recovers right-arm pushes as well as 0.2 / 0.2 does, 85-86%).
- In the joint model, reactivity to a push is set mostly by the observation tokens' schedule, not the
  pushed arm's: steepening only the right arm moves pushR from 11-13% to 15-17%; steepening the
  observation tokens too gives 36-46%.
- Not yet a C18 test: this toy has no task where one arm *benefits* from a shallower schedule, phi
  (right-arm delay) shows no interaction, and agreement is confounded by the model-fit residual.
- Eval default fixed: `wedge:gL=..,gR=..` without `gZ` used to leave the observation tokens
  on the linear schedule (joint rows in `runs/s0_het.jsonl` are confounded; use `runs/s0_het2.jsonl`). It now defaults to the steeper arm.

### Query-mode check of the joint model (is it a world-action model?) — `scripts/s0_wamcheck.py`

3000 held-out demonstrator windows, open loop, 4-step clean context, seed-0 40k-step joint model.
Position RMSE per coordinate in env units at lags 1 / 2 / 4 / 8 / 16 (per-step process noise 0.01;
typical action magnitude 0.046).

| query | lag 1 | 2 | 4 | 8 | 16 |
|---|---|---|---|---|---|
| copy last observation | 0.053 | 0.101 | 0.189 | 0.341 | 0.579 |
| constant velocity | 0.035 | 0.068 | 0.146 | 0.332 | 0.667 |
| noise floor given the actions | 0.010 | 0.014 | 0.020 | 0.028 | 0.040 |
| forward dynamics (actions given), 1 call | 0.020 | 0.021 | 0.023 | 0.025 | 0.035 |
| observations only (actions unknown), 16 calls | 0.028 | 0.034 | 0.052 | 0.105 | 0.098 |
| joint (both sampled), 16 calls | 0.028 | 0.034 | 0.050 | 0.099 | 0.096 |

- Inverse dynamics (future observations given, 1 call): action RMSE 0.005-0.006 at every lag, against
  action noise 0.004 and a posterior floor of about 0.0037.
- Policy sample vs the demonstrator's actual action: 0.008 at lag 1 rising to 0.025 at lag 16 (it is one
  sample from a multimodal distribution, so this is not an error measure beyond lag 1).
- Self-consistency of joint samples (predicted positions vs integrating the predicted actions):
  0.022 at lag 1, 0.052 at lag 16, i.e. about one step of motion by the end of the plan.
- Forward dynamics has a ~0.02 error floor at lag 1, twice the process noise: precision-limited, not
  horizon-limited. It beats the naive floor at lag 16 because the demonstrator's later actions reveal
  earlier noise.
- Representation learning is not tested: observations are the 7 true state numbers, there is no encoder.
