"""Skeleton for training an off-policy agent (DDPG / TD3 / SAC) on an Isaac Lab task.

Run from the IsaacLab folder with its venv active:
    cd ~/Desktop/IsaacLab && source my_venv/bin/activate
    ./isaaclab.sh -p ~/Desktop/RL/train_isaac.py --task Isaac-Cartpole-Direct --num_envs 64 --headless
"""

import argparse
import sys

import gymnasium as gym
import torch

import isaaclab_tasks  # noqa: F401  (registers the Isaac-* tasks)
from isaaclab.app import add_launcher_args, launch_simulation
from isaaclab_tasks.utils import resolve_task_config, setup_preset_cli

parser = argparse.ArgumentParser()
parser.add_argument("--task", type=str, default="Isaac-Cartpole-Direct")
parser.add_argument("--num_envs", type=int, default=64)
parser.add_argument("--total_steps", type=int, default=1_000_000)  # env steps (each one steps all envs)
parser.add_argument("--seed", type=int, default=0)
add_launcher_args(parser)  # adds --headless, --device, ...
args_cli, hydra_args = setup_preset_cli(parser)
sys.argv = [sys.argv[0]] + hydra_args


def main():
    torch.manual_seed(args_cli.seed)
    env_cfg, _ = resolve_task_config(args_cli.task, "")  # "" -> we don't use Isaac Lab's agent configs

    with launch_simulation(env_cfg, args_cli):
        env_cfg.scene.num_envs = args_cli.num_envs
        if args_cli.device is not None:
            env_cfg.sim.device = args_cli.device
        env_cfg.seed = args_cli.seed

        env = gym.make(args_cli.task, cfg=env_cfg)
        device = env.unwrapped.device
        num_envs = env.unwrapped.num_envs
        obs_dim = env.unwrapped.single_observation_space["policy"].shape[0]
        act_dim = env.unwrapped.single_action_space.shape[0]
        print(f"[INFO] task={args_cli.task} num_envs={num_envs} obs_dim={obs_dim} act_dim={act_dim} device={device}")

        # TODO: plug in your algorithm. Expected interface:
        #   agent.act(obs, explore=True) -> actions in [-1, 1], shape (num_envs, act_dim)
        #   buffer.add(obs, act, rew, next_obs, terminated)  -- all (num_envs, ...) GPU tensors
        #   agent.update(buffer)
        agent = None
        buffer = None

        obs, _ = env.reset()
        obs = obs["policy"]  # (num_envs, obs_dim), on GPU
        ep_return = torch.zeros(num_envs, device=device)

        for step in range(args_cli.total_steps):
            with torch.no_grad():
                if agent is None:  # placeholder: random actions
                    act = 2 * torch.rand(num_envs, act_dim, device=device) - 1
                else:
                    act = agent.act(obs, explore=True)

            next_obs, rew, terminated, truncated, info = env.step(act)
            next_obs = next_obs["policy"]

            # Envs auto-reset: for envs where (terminated | truncated), next_obs is already the
            # first obs of the NEW episode. Bootstrap mask must use `terminated` only (time-limit
            # truncation is not a true terminal state).
            if buffer is not None:
                buffer.add(obs, act, rew, next_obs, terminated.float())
                agent.update(buffer)

            # simple episode-return logging
            ep_return += rew
            done = terminated | truncated
            if done.any():
                print(f"step {step:>8d}  mean return of finished eps: {ep_return[done].mean().item():.2f}")
                ep_return[done] = 0.0

            obs = next_obs

        env.close()


if __name__ == "__main__":
    main()
