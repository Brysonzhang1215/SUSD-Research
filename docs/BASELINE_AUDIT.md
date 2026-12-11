# Baseline audit

The released 2D-Gunner evaluator opens policy checkpoint 10,000. At the sampler and optimizer settings in the same revision, that checkpoint represents **4,000,000 discovery transitions and 498,800 learner updates per seed**. Three seeds therefore require 12,000,000 training transitions before evaluation. The local work verifies the training path through 11,200 steps. It establishes a runnable baseline and a throughput estimate. Paper-level performance remains unmeasured.

## Reference, launchers and provenance

The reference SHA is `609778ec06e3d3c36a6344392c84d4140f13fcca`. The contributors credit METRA. The checkout contains the garage MIT notices (2019 Reinforcement Learning Working Group) at `LICENSE_garage` and `garaged/LICENSE`. The PettingZoo fork's license preserves Farama and other authors' MIT/Apache notices and Matthew Welch's font credit. Adroit, adept_models and Franka each carry Apache 2.0 files under `lexa/d4rl/`. The root license identifies garage specifically. This private wrapper fetches the authors’ source with its notices and stores the adapter diff separately. [Pinned tree](https://github.com/hadi-hosseini/SUSD/tree/609778ec06e3d3c36a6344392c84d4140f13fcca) · [Adapter diff](../configs/gunner.patch)

| Entry point | What the release executes |
|---|---|
| `src/pretrain.py` | Python module with an active `SUSDEldenKitchen()` assignment and commented alternatives. `algo="metra"` enters the `SUSD` constructor. The logs retain the METRA label. The wrapper explicitly selects `SUSDGunner()`. |
| `src/conf.py`, `src/utils.py`, `src/factorization.py` | Dataclass defaults and overrides, raw environment factories, normalization, reorderings, contiguous cuts and encoder constructors. `SUSDFrankaKitchenConfig` and `SUSDFetchConfig` are additional variants. The seven-entity paper Kitchen corresponds to Elden Kitchen. |
| `iod/iod.py`, `iod/susd.py`, `iod/sac_utils.py` | Evaluation before sampling, one collection pass per epoch, replay warm-up, joint encoder and dual/dynamics updates, intrinsic reward recomputation, SAC and target updates. |
| `garagei/experiment/option_local_runner.py`, `garagei/sampler/`, `garagei/replay_buffer/path_buffer_ex.py` | Count environment transitions from collected training paths. Workers run complete trajectories, checkpoints occur at the beginning of a zero-indexed epoch, replay samples individual transitions with replacement. |
| `src/train.py`, `src/child_policy_env_gunner.py` | Downstream high-level SAC with a serialized child. The active Gunner checkpoint literal selects a one-factor ablation. The wrapper accepts an explicit three-factor child and task. |
| `src/evaluations/` | Gunner continuous/bin coverage, Particle min/bin/continuous coverage, Ant and HalfCheetah coverage and zero-shot goals, Kitchen coverage/goals, decoder, DCI and high-level probes. Scripts select methods, paths and plot/eval mode in source. The Gunner bin script initially selects DUSDi/plot. |

The upstream README installs Python 3.8, its full frozen requirements with `--no-deps`, and editable copies of the root, garage and PettingZoo. Gunner uses vector states with no physics engine. The tested path places these checkout directories on the child interpreter's import path, pins Gym 0.17.2, Gymnasium 0.28.1, Torch 2.0.1 and NumPy 1.24.3, and defers imports for optional environments. Pinned Sentry 1.25.1 works with W&B 0.15.4. The full upstream file also lists TensorFlow 2.10.0, mujoco 2.2.1 and mujoco-py 2.1.2.14. The instructions and all exact commands are in the README. [Environment lock](../configs/gunner-lock.txt) · [Launch commands](../README.md)

## 2D-Gunner observations, actions and skills

The raw state is 18-dimensional. Rows below use zero-based raw indices and half-open encoder slices after permutation. A one-hot block can also be all zeros. The initial base is at (2.495, 2.495) in a world with upper coordinate 4.99.

| Paper entity | Code factor | Raw coordinates in encoder order | Slice |
|---|---|---|---|
| Agent | Base | 0, 1, 2, 3 for the occupied base cell, 12, 13 for base x/y | [0,6) |
| Ammo | Arm | 4, 5, 6, 7 for the grasped item, 14, 15 for arm x/y, 16 for gripper opening | [6,13) |
| Target | View | 8, 9, 10, 11 for the targeted object, 17 for view angle | [13,18) |

The policy emits six continuous actions in [−1,1]. Training's normalization wrapper scales the components by (0.30, 0.30, 0.15, 0.15, 0.15, 0.80) for base x/y, relative arm x/y, gripper and view. Observation normalization is off. Each rollout samples an independent standard Gaussian in six dimensions, divides the whole vector by its L2 norm, and holds it fixed for 50 steps. The three two-dimensional skill blocks therefore have variable individual lengths. The raw environment ends at 1,000 steps. The discovery worker uses the earlier 50-step horizon. Workers initialize with the training seed plus 10,000 times the worker number. [Environment](https://github.com/hadi-hosseini/SUSD/blob/609778ec06e3d3c36a6344392c84d4140f13fcca/envs/moma_2d/moma_2d_gym_env.py) · [Source-level tests](../tests/test_gunner.py)

## Learning objective and implementation differences

For group i, the encoder mean is a two-dimensional embedding. Define Δφᵢ = φᵢ(s′ᵢ) − φᵢ(sᵢ) and rᵢ = Δφᵢ · zᵢ. Each factor has its own mean and log-standard-deviation MLP. The forward path consumes only the mean, so the unused scale branch is included in allocated parameter counts and receives no encoder-loss gradient.

* **Encoder and constraint.** The code forms one batch objective from the sum of the three intrinsic rewards and a shared scalar penalty. For each transition, p = min(10⁻⁶, 1 − mean(Δφ²)), where the mean spans the six concatenated latent coordinates. Encoder loss is −mean(Σrᵢ + stopgrad(λ)p). The dual minimizes log(λ) mean(stopgrad(p)) with λ initially 3,000. Table 3 describes an initial λ for each factor. The release registers one shared scalar and duplicates the joint encoder loss across optimizer keys.
* **Dynamics and curiosity.** A full-state diagonal Gaussian predicts Δs from s, with independent ReLU MLPs for μ and log σ. Standard deviations are clamped to [10⁻⁶,10⁶]. Training minimizes the batch mean negative joint log likelihood. Let g be the geometric mean of 1/σ over all O observation coordinates. For factor i the release computes wᵢ = sqrt(Σⱼ∈ᵢ [((Δsⱼ − μⱼ)/σⱼ)/g]² / O). The denominator is 18 even for the five-coordinate view block. The weights can be zero. The code uses this standardized residual directly and does not add the Gaussian log-normalizer or an extra surprise floor.
* **Reward reaching SAC.** Mode 0 uses Σwᵢrᵢ and mode 2 uses Σrᵢ. The density and weights come from the pre-update minibatch. The encoder update runs, then rᵢ is recomputed from the updated encoders. The critic target is formed under `torch.no_grad()`. The raw discovery environment returns zero. The learner overwrites the replay reward field before building the critic target. A test injects a large extrinsic reward, captures the actual SAC argument and checks both modes against a hand-computed batch with static and moving factors.
* **SAC.** The actor takes 24 inputs, uses two shared tanh layers of width 1,024, and has separate mean and log-scale heads for six tanh-squashed Gaussian actions. Each ReLU critic takes 30 inputs and emits a scalar. Both critics share one Adam optimizer. The target uses the smaller target Q, the log-probability entropy term, discount 0.99 and the terminal mask. Each critic uses half MSE. Target mixing is 0.005 online plus 0.995 target. Temperature has target entropy −3 and starts at 0.01 in the discovery config. Table 3 reports 0.1. All eight Adam optimizers use 10⁻⁴. There is no adaptive change to the environment reward scale. [Learner](https://github.com/hadi-hosseini/SUSD/blob/609778ec06e3d3c36a6344392c84d4140f13fcca/iod/susd.py) · [SAC](https://github.com/hadi-hosseini/SUSD/blob/609778ec06e3d3c36a6344392c84d4140f13fcca/iod/sac_utils.py) · [Paper Appendix E](https://arxiv.org/html/2602.01619v2#A5)

### Reproduction patch

At the first real optimizer update, PyTorch 2.0.1 reported a tensor-version error on an encoder weight of shape [1024, 2]. The three losses in the release have identical values, share a forward graph and depend on all encoders. Stepping the first encoder invalidated the graph used by the next backward call. The patch zeros all encoder optimizers, differentiates the joint objective once, then steps each disjoint optimizer once. The numerical test checks the resulting parameter update against gradients at the common pre-step weights.

The adapter also isolates output paths, disables video, makes checkpoint 10,000 explicit and adds a replay-inclusive atomic resume snapshot. It logs factor statistics from the last minibatch of each logging epoch. It confines upstream diagnostic history to the intended first minibatch every 50 epochs. It surfaces worker exits during sampling. The downstream adapter reads the factor count from the checkpoint dictionary, passes the trained observation permutation by keyword, applies that order to the declared bounds, and casts the 19-coordinate high-level observation to the declared float32 dtype. Zero skill actions remain finite. These changes leave the task reward and optimizer equations intact. Worker random streams restart on a resumed run. A restored run is a continuation of the saved learner/replay state, with a new sampler stream. [Full patch](../configs/gunner.patch) · [Runner](../scripts/research_runner.py)

## Parameter counts and discovery budgets

For a width-1,024, two-hidden-layer MLP define M(i,o) = (i+1)×1024 + 1025×1024 + 1025×o. With O state coordinates, A actions and D=2N skill coordinates, actor size is M(O+D,2A)+1, each critic or target is M(O+D+A,1), each unconditioned Gaussian encoder has 2M(group width,2)+1, and dynamics has 2M(O,O)+1. The extra scalars are registered base scale parameters. Totals include target networks, log temperature and log λ. Auxiliary BatchNorm buffers and sampler policy copies are outside the reported module totals. Gunner counts were checked directly on the instantiated networks. Other rows are source-derived. [Counts by individual network](../results/environment-budgets.json) · [Recompute counts](../scripts/audit_budget.py)

| Environment and setting | O/A, factor widths | Actor | Each critic | Dynamics | All modules | FP32 weights |
|---|---|---:|---:|---:|---:|---:|
| 2D-Gunner | 18/6, 6·7·5 | 1,087,501 | 1,082,369 | 2,175,013 | 13,944,903 | 53.2 MiB |
| Elden Kitchen | 142/4, 33·22·18·19·22·14·14 | 1,218,569 | 1,215,489 | 2,683,165 | 23,791,951 | 90.8 MiB |
| Multi-Particle, grouped | 70/20, 10 groups of 7 | 1,183,785 | 1,164,289 | 2,388,109 | 52,711,682 | 201.1 MiB |
| Ant, active release | 29/8, 7·3·4·7·8 | 1,106,961 | 1,099,777 | 2,220,091 | 18,312,299 | 69.9 MiB |
| Ant, Appendix E | 29/8, 29 | 1,098,769 | 1,091,585 | 2,220,091 | 9,849,943 | 37.6 MiB |
| HalfCheetah, active release | 18/6, 2·14·2 | 1,087,501 | 1,082,369 | 2,175,013 | 13,944,903 | 53.2 MiB |
| HalfCheetah, Appendix E | 18/6, 18 | 1,083,405 | 1,078,273 | 2,175,013 | 9,713,725 | 37.1 MiB |

The measured Gunner encoders have 2,117,637, 2,119,685 and 2,115,589 parameters. Multi-Particle uses ten additional full-input Q networks and ten target copies. Its grouped state comprises one distance, four agent coordinates and two station coordinates for each agent. The paper also investigates 20 separate entities. Kitchen uses the UR5e position controller plus gripper, separating robot, pot, butter, meatball, button, stove and target. The raw groups in order are 113–141 then 0–3, 4–19 then 101–106, 20–37, 38–56, 57–72 then 107–112, 73–86, and 87–100. The active Ant/HalfCheetah partition settings differ from the one-factor paper runs. HalfCheetah also selects mode 1 (one full-state curiosity weight). Ant and HalfCheetah use preset observation normalization.

| At checkpoint 10,000 | Workers | Paths × horizon | Training steps | Warm-up-only epochs | Minibatch updates | Adam steps, active code |
|---|---:|---:|---:|---:|---:|---:|
| Gunner | 8 | 8 × 50 | 4,000,000 | 24 | 498,800 | 3,990,400 |
| Elden Kitchen | 8 | 8 × 50 | 4,000,000 | 24 | 498,800 | 5,985,600 |
| Multi-Particle | 8 | 8 × 50 | 4,000,000 | 24 | 498,800 | 12,470,000 |
| Ant | 8 | 8 × 200 | 16,000,000 | 6 | 499,700 | 4,997,000 |
| HalfCheetah | 4 | 8 × 200 | 16,000,000 | 6 | 499,700 | 3,997,600 |

The source starts learning as soon as replay reaches 10,000. Gunner epoch 25 reaches the threshold. Each eligible epoch runs 50 batches of 256 transitions. Hence (10,000−24)×50 = 498,800 update cycles. The paired critics share a step. The checkpoint is written before collection for zero-indexed epoch 10,000 in the original launcher. The adapter writes the same boundary immediately after completing 10,000 epochs. `SUSDConfig.n_epochs` actually defaults to 1,000,000. Following that cap on Gunner would collect 400 million transitions and execute 49,998,800 updates. No actor or encoder weights from the referenced `final_models` paths are tracked in the pinned tree. Table 3 specifies the epoch composition and omits a discovery epoch count. The 10,000 target is an inference from the release's evaluation files. Source seed defaults to 0. The paper reports three seeds in its downstream training curves and eight in the Ant/HalfCheetah goal evaluations. Training seed IDs and training hardware were not specified in the paper. [Gunner evaluator](https://github.com/hadi-hosseini/SUSD/blob/609778ec06e3d3c36a6344392c84d4140f13fcca/src/evaluations/bin_state_coverage_gunner.py) · [Paper](https://arxiv.org/html/2602.01619v2)

## Evaluation and downstream budgets

Discovery training evaluates 48 trajectories every 250 epochs on Gunner, beginning at epoch zero. Those add 96,000 evaluation transitions across a full run, outside the four million training steps. The separate released coverage evaluator uses eight repetitions, 100,001 transitions each, a fresh normalized skill and reset every 200 steps, stochastic actor actions and the raw environment action interface. Its grid uses rounded x/y, 150×150 bins on [0,4.5]² and clipped out-of-range indices. Appendix K specifies 50×50 without the numerical bounds. Our parallel 50×50 series uses the full [0,4.99]² extent. CSV columns identify each definition. The adapter fixes the skill and policy RNG seeds. The smoke used only 400 steps. [Seeded evaluator](../scripts/evaluate.py) · [Verified output](../results/heldout741/evaluation.json)

The two original Gunner high-level tasks are `lim` and `nolim`. Input consists of the reordered 18 coordinates plus normalized time. The six-dimensional high-level action becomes a unit-length skill. The frozen child executes its mean action, rescaled to the raw action limits, for five primitive steps. The controller receives the mean reward across that interval. Base and view targets follow the released four-phase schedule at 250 primitive-step intervals. In `lim`, the arm must hold the specified item for reward. Paper Appendix C describes changing/random targets. The release implements a fixed sequence. Table 4 gives skill sampling frequency 10, while the Gunner config uses 5. The config initializes high-level α at 0.1.

At 1,000 primitive steps the task terminates, after 200 high-level decisions despite the 500-decision worker cap. A full controller trains for 10,000 trajectories, or 2 million controller decisions and 10 million primitive transitions **per frozen policy and task**. With 1,000 decisions of replay warm-up, 499,800 SAC update cycles follow. Forty scheduled evaluations of 100 full trajectories add four million primitive steps per task. Garage's completion rate counts completed trajectories. Task success needs the goal predicate defined in the research plan. [Downstream launcher](https://github.com/hadi-hosseini/SUSD/blob/609778ec06e3d3c36a6344392c84d4140f13fcca/src/train.py) · [Task definitions](https://github.com/hadi-hosseini/SUSD/blob/609778ec06e3d3c36a6344392c84d4140f13fcca/envs/moma_2d/moma_2d_downstream_env.py)

## Measured resources and proposed price

The M1 Pro CPU (8 cores, 16 GiB, macOS 14.2.1) ran eight workers with one Torch thread each. Over four active epochs, sampling took 0.638 s for 1,600 steps and training took 23.099 s for 200 update cycles. The measured rates were **2,508.3 sampling steps/s and 8.658 updates/s**. The 15,000-capacity CPU calibration stored 11,200 samples and produced a 137,338,230-byte resume file. Array dtypes and shapes in that checkpoint give 741 bytes per replay slot, or 741 MB before metadata at full capacity. CUDA memory remains unmeasured. FP32 weights in the table are a lower bound on memory. Adam state, activations, allocator reservations, worker CUDA contexts, replay, logging and rendering add to it. [Raw timing rows](../results/cpu-calibration/progress.csv) · [Rates and forecast](../results/cpu-calibration/throughput.json)

The Runpod catalog on 2026-12-11 quoted a Secure Cloud RTX 4090 (24 GB) at $0.89/h in US-IL-1, with low availability. A 30 GB container disk at $0.10/GB-month and a 10 GB standard network volume at $0.09/GB-month add about $0.00534/h under a 730-hour monthly approximation. The table uses $0.89534/h and a 20% allowance for scheduled evaluation, snapshots, and transfers during a training allocation. External held-out coverage can run on the local CPU. No separate data-egress charge is assumed. The approved scope, rate and remaining time must accommodate any actual provider charges. [Runpod Pod pricing](https://docs.runpod.io/pods/pricing)

| Gunner scenario at 2,508 sampling steps/s | Update cycles/s | Hours per seed | USD per seed | USD for three |
|---|---:|---:|---:|---:|
| CPU throughput used as a planning proxy | 8.658 | 19.73 | 17.67 | 53.01 |
| GPU sensitivity example | 25 | 7.18 | 6.43 | 19.29 |
| GPU sensitivity example | 50 | 3.86 | 3.45 | 10.36 |

Use h = 1.2 × (training transitions / measured collection rate + update cycles / measured update rate) / 3,600. Gunner is the only timed discovery environment. The other rows supply their own step/update counts, worker counts and module-memory floors. At Gunner's rates Kitchen and Particle would also take 19.73 h, and Ant and HalfCheetah about 21.4 h each. Kitchen’s MuJoCo simulation, Particle’s auxiliary critics and the locomotion simulators change measured throughput. Reprice using an environment-specific calibration before requesting those runs.

The proposed first paid stage is **one 4090 calibration, up to one hour and $1 all-in**, with a 50-epoch workload (20,000 transitions, 1,300 update cycles). It uses the official `runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404` image as a host and a separate CPython 3.8.20/Torch 2.0.1+cu118 venv. A CUDA 12.8+ host can run the older wheel with a compatible driver. Hardware availability, driver, Ada compute capability, allocation/whole-device peak and eight-worker throughput require a real run. Record `nvidia-smi` before training and sample whole-device use during training, along with the learner's peak allocated/reserved memory. Export metrics and validate artifacts, then terminate the named pod and remove its volume. Price the three-seed phase from those measurements and obtain separate approval. [GPU calibration profile](../configs/gunner-gpu-calibration.json) · [PyTorch packages](https://pytorch.org/get-started/previous-versions/)

~~~sh
.venv/bin/python scripts/run.py configs/gunner-gpu-calibration.json --seed 3407 --output runs/4090-calibration
~~~
