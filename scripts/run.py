"""Run the pinned upstream CLI with explicit settings and an isolated output directory."""
import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

from source import PATCH, PIN, ROOT, SOURCE, verify


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--epochs", type=int, help="Total completed epochs, including a resumed run")
    parser.add_argument("--resume", type=Path, help="resume.pt from the same profile and seed")
    parser.add_argument("--child-policy", type=Path, help="Frozen discovery policy for downstream SAC")
    parser.add_argument("--task", choices=("lim", "nolim"))
    parser.add_argument("--device", choices=("cpu", "cuda"), help="Override the profile's training device")
    parser.add_argument("--weighting", choices=("adaptive", "uniform"), help="Discovery reward weighting")
    args = parser.parse_args()
    verify()
    settings = json.loads(args.config.read_text())
    downstream = "downstream_task" in settings
    if downstream != (args.child_policy is not None) or (args.task and not downstream):
        parser.error("A downstream profile and --child-policy must be supplied together")
    if args.weighting:
        if downstream:
            parser.error("--weighting applies to discovery")
        settings["susd_ablation_mode"] = 2 if args.weighting == "uniform" else 0
    if args.device:
        settings["use_gpu"] = int(args.device == "cuda")
    module = "src.train" if downstream else "src.pretrain"
    if downstream:
        settings["cp_path"] = str(args.child_policy.resolve(strict=True))
        if args.task:
            settings["downstream_task"] = args.task
    settings["seed"] = args.seed
    if args.epochs is not None:
        settings["n_epochs"] = args.epochs
    if args.resume is not None:
        settings.update(resume=True, resume_path=str(args.resume.resolve(strict=True)))
    if settings["n_epochs"] < 1:
        parser.error("epochs must be positive")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    env = os.environ.copy()
    env.pop("GARAGE_EXAMPLE_TEST_N_EPOCHS", None)
    env.update(
        PYTHONPATH=os.pathsep.join(map(str, [ROOT / "scripts", SOURCE, SOURCE / "garaged/src",
                                             SOURCE / "envs/Pettingzoo-skill"])),
        SUSD_CONFIG=json.dumps(settings), SUSD_OUTPUT=str(output), MPLBACKEND="Agg",
        MPLCONFIGDIR=str(ROOT / ".cache/matplotlib"), WANDB_MODE="disabled",
        PYTHONUNBUFFERED="1", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1",
    )
    record = {"upstream": PIN, "config": settings, "arguments": sys.argv[1:],
              "patch_sha256": hashlib.sha256(PATCH.read_bytes()).hexdigest(),
              "python": sys.version, "module": module}
    (output / "command.json").write_text(json.dumps(record, indent=2) + "\n")
    with (output / "console.log").open("w", buffering=1) as log:
        result = subprocess.run([sys.executable, "-m", module], cwd=output,
                                env=env, stdout=log, stderr=subprocess.STDOUT)
    if result.returncode:
        print((output / "console.log").read_text()[-4000:], file=sys.stderr)
        sys.exit(result.returncode)
    print(output / "summary.json")


if __name__ == "__main__":
    main()
