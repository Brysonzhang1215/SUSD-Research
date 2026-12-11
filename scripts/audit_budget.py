"""Count the pinned vector architectures and training budgets at checkpoint 10000."""
import json
import sys

from source import SOURCE, verify

sys.path[:0] = [str(SOURCE), str(SOURCE / "garaged/src")]
from src.conf import SUSDAntConfig, SUSDEldenKitchen, SUSDGunner, SUSDHalfCheetahConfig, SUSDParticle
from src.factorization import factorize_environment


def architecture(config, cuts, actions):
    obs, factors = cuts[-1], len(cuts) - 1
    latent = config.dim_option
    hidden = config.model_master_dim
    def mlp(inputs, outputs):
        return (inputs + 1) * hidden + (hidden + 1) * hidden + (hidden + 1) * outputs

    actor = mlp(obs + factors * latent, 2 * actions) + 1
    q = mlp(obs + factors * latent + actions, 1)
    dynamics = 2 * mlp(obs, obs) + 1
    encoders = [2 * mlp(b - a, latent) + 1 for a, b in zip(cuts, cuts[1:])]
    individual_q = factors if config.susd_q_function else 0
    count = actor + (4 + 2 * individual_q) * q + dynamics + sum(encoders) + 2
    per_epoch = config.traj_batch_size * config.max_path_length
    warmup_only = (config.sac_min_buffer_size - 1) // per_epoch
    updates = (10000 - warmup_only) * config.trans_optimization_epochs
    return dict(observations=obs, actions=actions, cuts=cuts, skill_dim=factors * latent,
                actor=actor, each_critic_or_target=q, encoder_by_factor=encoders, dynamics=dynamics,
                log_alpha=1, log_lambda=1, additional_critics=individual_q,
                additional_target_critics=individual_q, total_including_targets=count,
                module_weight_MiB=count * 4 / 2**20, rollout_workers=config.n_parallel,
                steps_per_epoch=per_epoch, training_steps=per_epoch * 10000, update_cycles=updates,
                adam_steps=updates * (5 + factors + individual_q))


if __name__ == "__main__":
    verify()
    records = {}
    for config, actions in [(SUSDGunner(), 6), (SUSDEldenKitchen(), 4), (SUSDParticle(), 20),
                            (SUSDAntConfig(), 8), (SUSDHalfCheetahConfig(), 6)]:
        cuts = factorize_environment(config)
        records[config.env] = architecture(config, cuts, actions)
        if config.env in ("ant", "half_cheetah"):
            records[config.env + "_paper_one_factor"] = architecture(config, [0, cuts[-1]], actions)
    print(json.dumps(records, indent=2))
