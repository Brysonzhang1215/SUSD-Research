import os
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "upstream/SUSD"
sys.path[:0] = list(map(str, [ROOT / "scripts", SOURCE, SOURCE / "garaged/src"]))
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache/matplotlib"))
os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np
import torch
import dowel_wrapper  # upstream import order
from iod.susd import SUSD
from garagei.torch.optimizers.optimizer_group_wrapper import OptimizerGroupWrapper
from src.conf import SUSDGunner
from src.factorization import factorize_environment
from src.utils import make_env


class GunnerContract(unittest.TestCase):
    def test_environment_and_prior(self):
        config = SUSDGunner()
        env = make_env(config, config.max_path_length)
        self.assertEqual(factorize_environment(config), [0, 6, 13, 18])
        self.assertEqual(env.action_space.shape, (6,))
        initial = env.reset()
        self.assertEqual(initial.shape, (18,))
        action = np.asarray([0.5, 0.2, 0.1, 0.0, -0.1, 0.7], dtype=np.float32)
        following, reward, done, info = env.step(action)
        self.assertEqual(reward, 0)
        self.assertFalse(done)
        np.testing.assert_allclose(following[4:6] - initial[4:6], [0.15, 0.06], atol=1e-6)
        np.testing.assert_equal(info["ori_obs"], initial)
        np.testing.assert_equal(info["next_ori_obs"], following)
        algo = SUSD.__new__(SUSD)
        algo.discrete, algo.unit_length, algo.N, algo.dim_option = False, True, 3, 2
        args = SimpleNamespace(_train_args=SimpleNamespace(batch_size=8))
        np.random.seed(3407)
        skills = np.stack([x["option"] for x in algo._get_train_trajectories_kwargs(args)["extras"]])
        self.assertEqual(skills.shape, (8, 6))
        np.testing.assert_allclose(np.linalg.norm(skills, axis=1), 1)
        self.assertFalse(np.allclose(np.linalg.norm(skills.reshape(8, 3, 2), axis=2), 1))

    def test_curiosity_and_uniform_reward(self):
        # A known encoder and a diagonal density isolate the upstream reward arithmetic.
        algo = SUSD.__new__(SUSD)
        algo.inner, algo.discrete, algo.N, algo.dim_option = True, False, 3, 2
        algo.dual_reg, algo.dual_dist, algo.dual_slack = True, "s2_from_s", 1e-6
        algo.dual_lam = SimpleNamespace(param=torch.tensor([0.0]))
        algo.do_print, algo.susd_dist_norm, algo.susd_q_function = False, False, False
        algo.partition_points = [0, 2, 4, 6]
        algo.traj_encoder = torch.nn.Identity()
        algo.option_policy = SimpleNamespace(process_observations=lambda x: x)
        algo._reward_scale_factor = 1
        # The geometric mean of inverse scales is 0.5, so skipping normalization fails.
        sigma = torch.tensor([1., 4., 2., 2., 2., 2.])
        def density(x):
            return torch.distributions.Independent(
                torch.distributions.Normal(torch.zeros_like(x), sigma.expand_as(x)), 1)
        algo.dist_predictor = density
        obs = torch.zeros((2, 6))
        next_obs = torch.tensor([[1., 0., 0., 0., 0., 2.], [0.] * 6])
        skill = torch.tensor([[1., 0., 1., 0., 0., -1.]]).expand(2, -1)
        for mode in (0, 2):
            with self.subTest(mode=mode):
                algo.susd_ablation_mode = mode
                data = dict(obs=obs, next_obs=next_obs, options=skill, next_options=skill,
                            actions=obs, dones=torch.zeros(2), rewards=torch.full((2,), 12345.0))
                metrics = {}
                algo._update_loss_te(metrics, data, None)
                expected_r = torch.tensor([[1., 0., -2.], [0., 0., 0.]])
                expected_csd = torch.tensor([[4/6, 0., 4/6], [0., 0., 0.]])
                torch.testing.assert_close(data["rewards"], expected_r)
                torch.testing.assert_close(data["csd_distances"], expected_csd)
                torch.testing.assert_close(metrics["LossDp"], -density(obs).log_prob(next_obs).mean())
                penalty = (1 - (next_obs - obs).square().mean(dim=1)).clamp(max=algo.dual_slack)
                for loss in metrics["LossTe"]:
                    torch.testing.assert_close(loss, -(expected_r.sum(dim=1) + penalty).mean())
                with patch("iod.susd.sac_utils.update_loss_qf") as receiver:
                    algo._update_loss_qf(None, metrics, data)
                weighted = expected_r * expected_csd.sqrt() if mode == 0 else expected_r
                torch.testing.assert_close(receiver.call_args.kwargs["rewards"], weighted.sum(dim=1))

    def test_joint_encoder_step(self):
        # All three optimizers must see the joint objective at the same pre-update weights.
        algo = SUSD.__new__(SUSD)
        algo.dual_reg = False
        params = [torch.nn.Parameter(torch.tensor(float(i))) for i in (1, 2, 3)]
        algo._optimizer = OptimizerGroupWrapper({
            f"traj_encoder_{i}": torch.optim.SGD([p], lr=0.05) for i, p in enumerate(params)})

        def joint():
            return (params[0] * params[1] + params[2]).square()

        expected = [p.detach() - 0.05 * grad for p, grad in zip(params, torch.autograd.grad(joint(), params))]
        def losses(metrics, batch, runner):
            value = joint()
            metrics["LossTe"] = [value.mean() for _ in params]
        with patch.object(algo, "_update_loss_te", side_effect=losses):
            algo._optimize_te({}, {}, None)
        for actual, reference in zip(params, expected):
            torch.testing.assert_close(actual, reference)


if __name__ == "__main__":
    unittest.main()
