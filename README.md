# SUSD-Research

This private repository reproduces the released SUSD training path for 2D-Gunner and defines a controlled test of learned state partitions. The CPU evidence covers discovery with both adaptive and uniform weights, a replay-inclusive restart, repeat evaluation and both frozen-policy downstream tasks. The experiments at paper scale are pending.

| Start here | Contents |
|---|---|
| [Baseline audit](docs/BASELINE_AUDIT.md) | Source-to-equation audit, training budgets, parameter counts, deviations and compute estimates |
| [Experiment log](EXPERIMENT_LOG.md) | Runs, failures, commands, timing and checkpoint evidence |
| [Research plan](docs/RESEARCH_PLAN.md) | Matched comparisons, held-out metrics, downstream protocol and staged schedule |
| [Results](results/) | Resolved configs, command logs, curves, weight quantiles and a fixed-seed rollout |
| [Tracking issue](https://github.com/Brysonzhang1215/SUSD-Research/issues/1) | Experiment status and compute decisions |

The reference is the authors’ implementation at `609778ec06e3d3c36a6344392c84d4140f13fcca`. SUSD builds on METRA. The checkout retains its component licenses. The wrapper records the pin and an integration patch. Source paths in the audit refer to this checkout. [SUSD paper](https://arxiv.org/html/2602.01619v2) · [Pinned implementation](https://github.com/hadi-hosseini/SUSD/tree/609778ec06e3d3c36a6344392c84d4140f13fcca) · [METRA](https://github.com/seohongpark/METRA)

## Install the Gunner environment

Run from the repository root with Git and CPython 3.8.20. A local Conda environment can supply that interpreter. The verified Mac run used a project-local CPython build and venv. The first command fetches the pinned tree and applies the patch. Subsequent calls verify the same checkout.

~~~sh
python3.8 scripts/source.py
python3.8 -m venv .venv
.venv/bin/python -m pip install pip==23.2.1 setuptools==65.5.0 wheel==0.38.4
.venv/bin/python -m pip install --no-build-isolation -r configs/gunner-lock.txt
.venv/bin/python -m pip check
~~~

For a Linux RTX 4090, insert the following command **before** installing the lock. It selects the upstream Torch version with CUDA 11.8. Record the installed Linux packages with `pip freeze`, then verify `torch.cuda.is_available()`, device name and a real minibatch. The local CPU evidence used Torch 2.0.1. The GPU path still requires hardware verification. [PyTorch wheel index](https://download.pytorch.org/whl/cu118/torch/) · [PyTorch previous versions](https://pytorch.org/get-started/previous-versions/)

~~~sh
.venv/bin/python -m pip install 'torch==2.0.1+cu118' --extra-index-url https://download.pytorch.org/whl/cu118
~~~

The runner imports garage, garagei and the local PettingZoo fork directly from the pin. The lock covers the Gunner vector-state path. The upstream README documents its larger environment, including the three editable installs. [Upstream installation](https://github.com/hadi-hosseini/SUSD/blob/609778ec06e3d3c36a6344392c84d4140f13fcca/README.md)

## Run the CPU checks

Each run needs a new output directory. The checkpoint argument must point to a trusted local artifact because the release serializes Python modules.

~~~sh
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python scripts/run.py configs/gunner-smoke.json --seed 3407 --output runs/oracle-3407
.venv/bin/python scripts/run.py configs/gunner-smoke.json --seed 3407 --weighting uniform --output runs/uniform-3407
.venv/bin/python scripts/run.py configs/gunner-smoke.json --seed 3407 --epochs 4 --resume runs/oracle-3407/resume.pt --output runs/oracle-resumed
.venv/bin/python scripts/evaluate.py runs/oracle-3407/option_policy3.pt --seeds 741 --steps 400 --output runs/heldout741
.venv/bin/python scripts/run.py configs/gunner-cpu-calibration.json --seed 3407 --output runs/cpu-calibration
.venv/bin/python scripts/audit_budget.py
for task in lim nolim
do
  .venv/bin/python scripts/run.py configs/gunner-downstream-smoke.json --seed 3407 --child-policy runs/oracle-3407/option_policy3.pt --task "$task" --output "runs/downstream-$task"
done
~~~

## Full Gunner commands

Run on an approved GPU allocation. Each discovery seed targets checkpoint 10,000. This is the checkpoint used by the released Gunner evaluators. The full evaluation uses eight held-out streams and 100,001 steps per stream. The same frozen discovery policy feeds both high-level tasks.

~~~sh
for seed in 3407 3408 3409
do
  .venv/bin/python scripts/run.py configs/gunner-baseline.json --seed "$seed" --output "runs/oracle-$seed-full"
  .venv/bin/python scripts/evaluate.py "runs/oracle-$seed-full/option_policy10000.pt" --output "runs/oracle-$seed-eval"
done
~~~

For the uniform comparison substitute `configs/gunner-uniform.json` and give it its own output paths. For downstream training use the command below for each task, method and training seed. Raw replay and snapshots stay under the ignored run directory.

~~~sh
.venv/bin/python scripts/run.py configs/gunner-downstream.json --seed 3407 --child-policy runs/oracle-3407-full/option_policy10000.pt --task lim --output runs/oracle-3407-full-lim
~~~

The baseline lives on `codex/baseline`. The learned-factor branch `codex/learned-factors` starts from the audited baseline. The protocol requires a working matched C/D comparison before learned-factor training.
