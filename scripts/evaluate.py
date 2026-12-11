"""Seeded coverage on the raw Gunner environment used by the released evaluator."""
import argparse
import csv
import hashlib
import json
import os
import sys
from pathlib import Path

from source import ROOT, SOURCE, verify

sys.path[:0] = [str(SOURCE), str(SOURCE / "garaged/src")]
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache/matplotlib"))
os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np
import torch
import dowel_wrapper
from src.conf import SUSDGunner
from src.utils import make_env


def coverage(policy, seed, steps, curve, rollout):
    # The reference evaluates the raw env, bypassing the train-time action rescaler.
    env = make_env(SUSDGunner(), 50).unwrapped
    rng = np.random.RandomState(seed)
    torch.manual_seed(seed)
    visited, release_bins, paper_bins = set(), set(), set()
    release_edges = np.linspace(0., 4.5, 151)
    paper_edges = np.linspace(0., env.limit, 51)
    digest = hashlib.sha256()
    changes = np.zeros(3, dtype=np.int64)
    # The release draws an initial skill on reset and immediately replaces it at step 0.
    rng.randn(6)
    for t in range(steps):
        if t % 200 == 0:
            skill = rng.randn(6)
            skill /= np.linalg.norm(skill)
            obs = env.reset()
        input_tensor = torch.tensor(np.concatenate([obs, skill]), dtype=torch.float32)[None, :]
        action, _ = policy.get_action(input_tensor)
        following, reward, _, _ = env.step(action[0])
        if reward != 0:
            raise AssertionError("Unexpected extrinsic reward in the discovery environment")
        delta = np.abs(following - obs)
        changes += [np.any(delta[a:b] > 1e-6) for a, b in ((0, 6), (6, 13), (13, 18))]
        digest.update(np.asarray(following, dtype="<f8").tobytes())
        if t < 200:
            rollout.writerow([seed, t + 1, *skill, *action[0], *following])
        obs = following
        pair = tuple(round(v, 2) for v in env.agent_pos)
        visited.add(pair)
        release_bins.add(tuple(np.clip(np.digitize(pair, release_edges) - 1, 0, 149)))
        paper_bins.add(tuple(np.clip(np.digitize(env.agent_pos, paper_edges) - 1, 0, 49)))
        if (t + 1) % 200 == 0 or t + 1 == steps:
            curve.writerow([seed, t + 1, len(visited), len(release_bins)/22500, len(paper_bins)/2500])
    return dict(eval_seed=seed, steps=steps, unique_base_positions=len(visited),
                release_bins_visited=len(release_bins), paper_bins_visited=len(paper_bins),
                steps_with_factor_change=changes.tolist(), trajectory_sha256=digest.hexdigest())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("policy", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(8)))
    parser.add_argument("--steps", type=int, default=100001)
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("steps must be positive")
    verify()
    torch.set_num_threads(1)
    checkpoint = torch.load(args.policy, map_location="cpu")
    if (checkpoint["N"], checkpoint["dim_option"], checkpoint["discrete"]) != (3, 2, 0):
        raise ValueError("Expected the three-factor continuous Gunner policy")
    policy = checkpoint["policy"].cpu().eval()
    args.output.mkdir(parents=True, exist_ok=False)
    with (args.output / "coverage.csv").open("w", newline="") as fp, (
            args.output / "first_rollouts.csv").open("w", newline="") as fr:
        curve, rollout = csv.writer(fp), csv.writer(fr)
        curve.writerow(["eval_seed", "steps", "unique_xy", "fraction_150x150_release",
                        "fraction_50x50_full_extent"])
        rollout.writerow(["eval_seed", "step"] + [f"z{i}" for i in range(6)] +
                         [f"a{i}" for i in range(6)] + [f"obs{i}" for i in range(18)])
        records = [coverage(policy, seed, args.steps, curve, rollout) for seed in args.seeds]
    report = {"policy_file": args.policy.name, "policy_sha256": hashlib.sha256(args.policy.read_bytes()).hexdigest(),
              "seeds": records}
    (args.output / "evaluation.json").write_text(json.dumps(report, indent=2) + "\n")
    print(args.output / "evaluation.json")


if __name__ == "__main__":
    main()
