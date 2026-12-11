# Experiment log

## 2026-12-11 — 2D-Gunner baseline bootstrap

**Result.** Adaptive and uniform SUSD trained in the authors’ Gunner environment. The actor, both critics, three encoders, dynamics density, entropy temperature and dual updated with finite parameters and finite observed gradients. Both target critics moved by exponential averaging. A saved learner continued from the recorded replay and optimizer states. The two frozen-policy downstream tasks ran. All results on this page were obtained on the local CPU.

Source SHA `609778ec06e3d3c36a6344392c84d4140f13fcca`. Hardware was an Apple M1 Pro, eight CPU cores, 16 GiB memory, macOS 14.2.1 arm64. Runtime was project-local CPython 3.8.20, Torch 2.0.1, NumPy 1.24.3, Gym 0.17.2 and Gymnasium 0.28.1. The run seed was 3407. Each row's directory includes the resolved config and command. Paths in archived command/config files are relative to the research repository. The original raw outputs and large binary snapshots were kept out of Git. [Environment lock](configs/gunner-lock.txt) · [Exact launch commands](README.md)

| Run | Training interactions | Learner cycles | Evidence |
|---|---:|---:|---|
| C, oracle adaptive | 1,200 primitive | 12 | [Summary](results/oracle-3407/summary.json) · [Losses, weights and rewards](results/oracle-3407/updates.jsonl) · [Command](results/oracle-3407/command.json) |
| D, oracle uniform | 1,200 primitive | 12 | [Summary](results/uniform-3407/summary.json) · [Unit weights](results/uniform-3407/updates.jsonl) |
| C, restart after epoch 3 | 1,200 → 1,600 primitive | 12 → 16 on each of eight optimizers | [Restored state](results/oracle-resumed/summary.json) · [Command](results/oracle-resumed/command.json) |
| C, eight-worker CPU calibration | 11,200 primitive | 200 | [Epoch curves](results/cpu-calibration/progress.csv) · [Final state](results/cpu-calibration/summary.json) · [Throughput](results/cpu-calibration/throughput.json) |
| Frozen C child, `lim` | 30 decisions / 150 primitive | 6 high-level cycles | [Network changes](results/downstream-lim/summary.json) · [Evaluation](results/downstream-lim/progress_eval.csv) |
| Frozen C child, `nolim` | 30 decisions / 150 primitive | 6 high-level cycles | [Network changes](results/downstream-nolim/summary.json) · [Evaluation](results/downstream-nolim/progress_eval.csv) |

### Discovery, weighting and restart checks

The smoke profile uses one sampler worker, 8 trajectories of length 50, 400 replay transitions before the first update, capacity 2,000 and four updates of batch size 256 per epoch. All hidden layers keep the release width of 1,024. The calibration restores the eight workers, 10,000 warm-up and 50 updates per eligible epoch. It uses a 15,000-slot replay store for its 11,200-transition prefix. Its first active minibatch occurs at 10,000 transitions. The ordinary release evaluation at epoch zero collected 48 trajectories. The CPU calibration's last four epochs give 1,600/0.637874 = 2,508.3 sampling steps/s and 200/23.099284 = 8.658 update cycles/s. The logging library establishes the CSV schema during warm-up, so later losses and per-factor statistics are recorded separately in JSONL. [Calibration updates](results/cpu-calibration/updates.jsonl) · [Evaluation log](results/cpu-calibration/progress_eval.csv)

Three unit tests exercise the actual training wrapper, skill norms, hand-calculated Gaussian residuals and both rewards reaching the SAC target, and a coupled encoder update against a reference gradient. The test batch includes moving and stationary factors, nonunit variance scales with nonunit geometric mean, and an extrinsic reward sentinel. [Test source](tests/test_gunner.py) · [Test output](results/unit-tests.log)

The saved snapshot includes replay arrays, learner, optimizer states, epoch/transition counters and main-process RNG states. The restarted trainer read 1,200 transitions before sampling its next 400. Each optimizer advanced from 12 to 16. A new worker process restarts its own random stream, so an uninterrupted run and a restarted run can diverge. Direct policy exports retain the keys expected by the authors’ evaluators. [Restart summary](results/oracle-resumed/summary.json)

### Fixed-seed evaluation and transfer

Two independent processes evaluated the same epoch-3 policy with evaluation seed 741 and 400 transitions. The JSON, coverage curve and first 200-step rollout matched byte for byte. The trajectory SHA-256 was `2d13bda8bd469fe9de71056feccfce4c578334221b74635ca9c2733f34969c5e`. The run visited 387 rounded base positions, 367/22,500 release-grid bins and 333/2,500 bins on the full physical extent. Base, arm and view changed on 398, 394 and 385 transitions respectively. The epoch-3 policy file SHA-256 was `495aa628b502232e20c7df8cca8c95e85c7c9e9f9bbdb86b8441e038237a19cb`. The initial smoke and the instrumented repeat produced the same policy file. These are short-run diagnostics. [Evaluation JSON](results/heldout741/evaluation.json) · [Coverage CSV](results/heldout741/coverage.csv) · [Representative rollout](results/heldout741/first_rollouts.csv)

Each high-level test used that same child and shortened the controller horizon to ten decisions. It trained three epochs and evaluated two episodes before each epoch. Final recorded evaluation returns were 0.0 for `lim` and 6.0 for `nolim`, on the shortened horizon. Child parameter hashes stayed fixed while the controller, critics, targets and temperature changed. The comparison protocol uses full-length task episodes and independently trained full-budget children. [Constrained task](results/downstream-lim/) · [Unconstrained task](results/downstream-nolim/)

### Failures and applied fixes

| Attempt | Observed failure | Change and verification |
|---|---|---|
| Initial Gunner launch | W&B imported an incompatible Sentry SDK without `Hub` | Locked Sentry 1.25.1 from the release requirements. |
| Importing shared dependencies | Eager garage algorithm imports required TensorFlow. Gymnasium was also required by a shared utility. | Deferred unused algorithm/environment imports and pinned Gymnasium. Verified the real reset/step and launcher. |
| First trainable batch | Autograd reported an in-place version mismatch on a [1024, 2] encoder weight during the second backward. | One joint backward precedes the three optimizer steps. Unit and real-network tests passed. |
| First downstream launch | The child checkpoint's factor count was read as an object attribute, and the constructor supplied a boolean where the permutation was expected. After correcting those, the sampler rejected reordered observations against the old bounds. | Read the dictionary key, use the discovery permutation, reorder the bounds and return the declared dtype. Both tasks collected real transitions and trained. Worker exits now propagate to the parent. |
| Rechecking the checkout | Local cloud storage offloaded upstream Git metadata during a later check. | Checked the recorded patch against a fresh pristine checkout of the same commit, reapplied it and verified the diff. Source preparation now addresses the upstream Git directory explicitly. |

The calibration predates the downstream adapter and the final change to diagnostic logging cadence. A fresh checkout applied the final patch, rebuilt CPython 3.8.20 and the environment from the documented lock, and passed all three tests. Its independent 1,200-step Gunner run reproduced the first policy file byte for byte. [Clean-install evidence](results/clean-install.json) · [Integration diff](configs/gunner.patch)

### Compute status

Runpod spend for these runs was $0. GPU VRAM and GPU throughput are pending a paid calibration. The three-seed projection at the measured CPU rates and the catalog GPU price is 59.2 serial hours and $53.01 for oracle discovery, with an additional costed phase for uniform weights. The Linux CUDA wheel was identified and the CPU tests passed. The GPU image/driver combination still needs an actual hardware run. [Calibration and price assumptions](docs/BASELINE_AUDIT.md) · [Full schedule](docs/RESEARCH_PLAN.md)
