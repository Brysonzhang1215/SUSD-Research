"""Use the upstream sampler and learner with resumable epoch-boundary snapshots."""
import hashlib
import json
import os
import platform
import random
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import torch

from garagei.experiment.option_local_runner import OptionLocalRunner
from garagei.sampler.option_multiprocessing_sampler import OptionMultiprocessingSampler
from source import PIN


def gunner_config(default):
    config = replace(default, **json.loads(os.environ["SUSD_CONFIG"]))
    if config.use_gpu and not torch.cuda.is_available():
        raise RuntimeError("This profile requests CUDA but the runtime has no CUDA device")
    return config


def save_atomic(value, path):
    temporary = path.with_suffix(".tmp")
    torch.save(value, temporary)
    os.replace(temporary, path)


def networks(algo):
    modules = {"actor": algo.option_policy, "critic1": algo.qf1, "critic2": algo.qf2,
               "target1": algo.target_qf1, "target2": algo.target_qf2, "log_alpha": algo.log_alpha}
    if algo.dist_predictor is not None:
        modules.update(dynamics=algo.dist_predictor, log_lambda=algo.dual_lam)
        modules.update({f"encoder{i}": encoder for i, encoder in enumerate(algo.traj_encoder.encoders)})
    return modules


def fingerprint(module):
    digest = hashlib.sha256()
    for parameter in module.parameters():
        digest.update(parameter.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


class ResearchRunner(OptionLocalRunner):
    def __init__(self, context, config):
        super().__init__(context)
        self.config = config
        self.output = Path(context.snapshot_dir)
        self.start_epoch = 0

    def continue_run(self, make_env):
        # Read only checkpoints produced by this experiment.
        state = torch.load(self.config.resume_path, map_location="cuda" if self.config.use_gpu else "cpu")
        ignored = {"resume", "resume_path", "n_epochs"}
        current = asdict(self.config)
        # The official constructor fills in N after inspecting the environment.
        current["N"] = state["algo"].N
        if state["upstream"] != PIN or any(current[k] != v for k, v in state["config"].items() if k not in ignored):
            raise ValueError("Checkpoint configuration or upstream revision differs")
        self.config.N = current["N"]
        self.start_epoch = state["completed_epochs"]
        if self.config.n_epochs <= self.start_epoch:
            raise ValueError("Resume requires a larger total epoch budget")
        self.setup(algo=state["algo"], env=make_env(), make_env=make_env,
                   sampler_cls=OptionMultiprocessingSampler,
                   sampler_args=dict(n_thread=self.config.n_thread), n_workers=self.config.n_parallel)
        self._stats.total_env_steps = state["environment_steps"]
        self._stats.total_itr = self.start_epoch
        random.setstate(state["python_rng"])
        np.random.set_state(state["numpy_rng"])
        torch.set_rng_state(state["torch_rng"].cpu())
        if self.config.use_gpu:
            torch.cuda.set_rng_state_all([s.cpu() for s in state["cuda_rng"]])
        self.run_to_budget()

    def step_epochs(self, **kwargs):
        self._train_args.start_epoch = self.start_epoch
        yield from super().step_epochs(**kwargs)

    def record_update(self, metrics, batch):
        """Record the last training minibatch of each logging epoch."""
        if (self.step_itr + 1) % self.config.n_epochs_per_log:
            return
        with torch.no_grad():
            scalar = {k: float(v) for k, v in metrics.items() if torch.is_tensor(v) and v.numel() == 1}
            scalar["encoder_losses"] = [float(v) for v in metrics["LossTe"]]
            weights = batch["csd_distances"].sqrt()
            if self.config.susd_ablation_mode == 2:
                weights = torch.ones_like(weights)
            quantiles = torch.tensor([0.05, 0.5, 0.95], device=weights.device)
            record = {"completed_epochs": self.step_itr + 1, "environment_steps": self.total_env_steps,
                      "last_minibatch": scalar,
                      "weight_q05_q50_q95": torch.quantile(weights, quantiles, dim=0).tolist(),
                      "reward_q05_q50_q95": torch.quantile(batch["rewards"], quantiles, dim=0).tolist()}
        with (self.output / "updates.jsonl").open("a") as stream:
            stream.write(json.dumps(record, allow_nan=False) + "\n")

    def save(self, epoch, new_save=False, pt_save=False, pkl_update=False):
        if not epoch:
            return
        algo = self._algo
        policy_info = {"discrete": algo.discrete, "dim_option": algo.dim_option, "N": algo.N}
        if new_save or pt_save:
            save_atomic(dict(policy_info, policy=algo.option_policy), self.output / f"option_policy{epoch}.pt")
        if new_save and algo.dist_predictor is not None:
            save_atomic(dict(policy_info, traj_encoder=algo.traj_encoder), self.output / f"traj_encoder{epoch}.pt")
        if pkl_update:
            state = dict(upstream=PIN, config=asdict(self.config), completed_epochs=epoch,
                         environment_steps=self.total_env_steps, algo=algo,
                         python_rng=random.getstate(), numpy_rng=np.random.get_state(),
                         torch_rng=torch.get_rng_state(),
                         cuda_rng=torch.cuda.get_rng_state_all() if self.config.use_gpu else [])
            save_atomic(state, self.output / "resume.pt")

    def run_to_budget(self):
        modules = networks(self._algo)
        child = getattr(self._env, "child_policy", None)
        if child is not None:
            modules["frozen_child"] = child
        before = {name: fingerprint(module) for name, module in modules.items()}
        replay_before = self._algo.replay_buffer.n_transitions_stored
        (self.output / "config.json").write_text(json.dumps(asdict(self.config), indent=2) + "\n")
        self.train(n_epochs=self.config.n_epochs, batch_size=self.config.traj_batch_size)
        if self.step_itr != self.config.n_epochs:
            raise RuntimeError("The trainer stopped before the requested epoch")
        self.save(self.step_itr, new_save=True, pkl_update=True)
        report = {}
        for name, module in modules.items():
            gradients = [p.grad for p in module.parameters() if p.grad is not None]
            report[name] = dict(parameters=sum(p.numel() for p in module.parameters()),
                                changed=before[name] != fingerprint(module),
                                finite_parameters=all(torch.isfinite(p).all().item() for p in module.parameters()),
                                finite_gradients=all(g.isfinite().all().item() for g in gradients) if gradients else None)
        updates = {}
        for key, optimizer in self._algo._optimizer._optimizers.items():
            updates[key] = max((int(s["step"]) for s in optimizer.state.values() if "step" in s), default=0)
        summary = dict(upstream=PIN, seed=self.config.seed, start_epoch=self.start_epoch,
                       completed_epochs=self.step_itr, environment_steps=self.total_env_steps,
                       replay_before=replay_before, replay_after=self._algo.replay_buffer.n_transitions_stored,
                       optimizer_steps=updates, networks=report, python=platform.python_version(),
                       platform=platform.platform(), torch=str(torch.__version__), numpy=np.__version__,
                       cuda=torch.version.cuda, device=str(self._algo.device),
                       gpu_peak_allocated_bytes=torch.cuda.max_memory_allocated() if self.config.use_gpu else None)
        if child is not None:
            summary.update(task=self.config.downstream_task, primitive_environment_steps=(
                self.total_env_steps * self.config.cp_multi_step))
            if report["frozen_child"]["changed"]:
                raise RuntimeError("The downstream controller changed the child policy")
        if self.config.use_gpu:
            summary.update(gpu_name=torch.cuda.get_device_name(),
                           gpu_total_bytes=torch.cuda.get_device_properties(0).total_memory,
                           gpu_peak_reserved_bytes=torch.cuda.max_memory_reserved())
        (self.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
