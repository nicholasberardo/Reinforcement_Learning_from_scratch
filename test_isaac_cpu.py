"""Smoke test: run an Isaac Lab task with CPU physics and push its transitions through ReplayBuffer.

Run from the IsaacLab folder with its venv active:
    cd ~/Desktop/IsaacLab && source my_venv/bin/activate
    ./isaaclab.sh -p ~/Desktop/RL/test_isaac_cpu.py --headless
Options: --task Isaac-Ant-Direct --num_envs 4 --steps 300

Prints PASS/FAIL per check and exits with code 1 if anything failed.
"""

import argparse
import os
import sys

import gymnasium as gym
import torch

import isaaclab_tasks  # noqa: F401  (registers the Isaac-* tasks)
from isaaclab.app import add_launcher_args, launch_simulation
from isaaclab_tasks.utils import resolve_task_config, setup_preset_cli

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ddpg import ReplayBuffer  # noqa: E402

parser = argparse.ArgumentParser()
parser.add_argument("--task", type=str, default="Isaac-Cartpole-Direct")
parser.add_argument("--num_envs", type=int, default=4)
parser.add_argument("--steps", type=int, default=300)  # long enough for Cartpole episodes to end
parser.add_argument("--capacity", type=int, default=500)
parser.add_argument("--batch_size", type=int, default=32)
add_launcher_args(parser)
parser.set_defaults(device="cpu")  # CPU physics: does not need free GPU memory for PhysX
args_cli, hydra_args = setup_preset_cli(parser)
sys.argv = [sys.argv[0]] + hydra_args

failures = []


def check(name, cond, detail=""):
    print(f"[{'PASS' if cond else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))
    if not cond:
        failures.append(name)


def main():
    torch.manual_seed(0)
    env_cfg, _ = resolve_task_config(args_cli.task, "")

    with launch_simulation(env_cfg, args_cli):
        env_cfg.scene.num_envs = args_cli.num_envs
        env_cfg.sim.device = args_cli.device
        env = gym.make(args_cli.task, cfg=env_cfg)

        n = env.unwrapped.num_envs
        device = env.unwrapped.device
        obs_dim = env.unwrapped.single_observation_space["policy"].shape[0]
        act_dim = env.unwrapped.single_action_space.shape[0]
        print(f"[INFO] task={args_cli.task} num_envs={n} obs_dim={obs_dim} act_dim={act_dim} device={device}")

        # ---- environment interface ----
        obs, _ = env.reset()
        check("reset() returns dict with 'policy'", isinstance(obs, dict) and "policy" in obs)
        obs = obs["policy"]
        check("obs shape is (num_envs, obs_dim)", tuple(obs.shape) == (n, obs_dim), str(tuple(obs.shape)))
        check("obs is on CPU", obs.device.type == "cpu", str(obs.device))

        buffer = ReplayBuffer(obs_dim, act_dim, args_cli.capacity)
        n_terminated = n_truncated = 0
        finite = True

        for _ in range(args_cli.steps):
            act = 2 * torch.rand(n, act_dim, device=device) - 1
            next_obs, rew, terminated, truncated, _ = env.step(act)
            next_obs = next_obs["policy"]

            finite &= bool(torch.isfinite(next_obs).all() and torch.isfinite(rew).all())
            n_terminated += int(terminated.sum())
            n_truncated += int(truncated.sum())

            # ReplayBuffer.add takes one transition at a time -> loop over envs
            for i in range(n):
                buffer.add(obs[i], act[i], rew[i], next_obs[i], terminated[i].float())
            obs = next_obs

        check("step() reward shape is (num_envs,)", tuple(rew.shape) == (n,), str(tuple(rew.shape)))
        check("terminated/truncated are bool (num_envs,)",
              terminated.dtype == torch.bool and tuple(truncated.shape) == (n,))
        check("obs and rewards are finite", finite)
        check("at least one episode ended (auto-reset path exercised)",
              n_terminated + n_truncated > 0, f"terminated={n_terminated} truncated={n_truncated}")

        # ---- replay buffer ----
        expected_len = min(args_cli.steps * n, args_cli.capacity)
        check("len(buffer) is capped at capacity", len(buffer) == expected_len, f"{len(buffer)} vs {expected_len}")
        check("ptr wrapped correctly", buffer.ptr == (args_cli.steps * n) % args_cli.capacity, f"ptr={buffer.ptr}")

        try:
            batch = buffer.sample(args_cli.batch_size)
        except Exception as e:  # noqa: BLE001
            check("sample() runs", False, f"{type(e).__name__}: {e}")
        else:
            check("sample() returns 5 tensors (obs, act, rew, next_obs, done)",
                  isinstance(batch, (tuple, list)) and len(batch) == 5, f"got {type(batch).__name__}")
            if isinstance(batch, (tuple, list)) and len(batch) == 5:
                b_obs, b_act, b_rew, b_next, b_done = batch
                B = args_cli.batch_size
                check("batch shapes", (tuple(b_obs.shape), tuple(b_act.shape), tuple(b_rew.shape),
                                       tuple(b_next.shape), tuple(b_done.shape))
                      == ((B, obs_dim), (B, act_dim), (B, 1), (B, obs_dim), (B, 1)))
                check("sampled actions within [-1, 1]", bool((b_act.abs() <= 1).all()))
                check("done values are 0 or 1", bool(((b_done == 0) | (b_done == 1)).all()))

        env.close()

    print(f"\n{'ALL CHECKS PASSED' if not failures else f'{len(failures)} FAILED: ' + ', '.join(failures)}")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
