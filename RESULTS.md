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

### C21 delusion T-maze (seed 0 only; seeds 1-2 pending) — `scripts/s0_tmaze.py`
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
