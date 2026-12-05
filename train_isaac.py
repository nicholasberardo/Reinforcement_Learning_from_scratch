"""Skeleton for training an off-policy agent (DDPG / TD3 / SAC) on an Isaac Lab task.

Run from the IsaacLab folder with its venv active:
    cd ~/Desktop/IsaacLab && source my_venv/bin/activate
    ./isaaclab.sh -p ~/Desktop/RL/train_isaac.py --task Isaac-Cartpole-Direct --num_envs 64 --headless
"""

import argparse
import sys

import gymnasium as gym
import torch
from torch.utils.tensorboard import SummaryWriter

from ddpg import ReplayBuffer, DDPG

import isaaclab_tasks  # noqa: F401  (registers the Isaac-* tasks)
from isaaclab.app import add_launcher_args, launch_simulation
from isaaclab_tasks.utils import resolve_task_config, setup_preset_cli

parser = argparse.ArgumentParser()
parser.add_argument("--task", type=str, default="Isaac-Cartpole-Direct")
parser.add_argument("--num_envs", type=int, default=64)
parser.add_argument("--total_steps", type=int, default=1_000_000)  # env steps (each one steps all envs)
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--save_step", type=int, default=1000)
parser.add_argument("--keep_step", type=int, default=4000)
parser.add_argument("--resume", action="store_true")
parser.add_argument("--log_every", type=int, default=100)  # log losses every N steps (.item() syncs the GPU)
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

        agent = DDPG(obs_dim, act_dim, device)
        buffer = ReplayBuffer(obs_dim,act_dim,1_000_000,device)

        init_step = 0 
        if args_cli.resume:
            # +1: the checkpoint was saved after that step had finished
            init_step = agent.load("/home/adminalp/Desktop/RL/ckpt/ddpg/last.pth") + 1

        # purge_step: on resume, drops any points the old run logged after the checkpoint;
        # on a fresh run (init_step=0) it clears the previous run's curves in this folder.
        writer = SummaryWriter(log_dir="/home/adminalp/Desktop/RL/runs/ddpg_" + args_cli.task, purge_step=init_step)

        obs, _ = env.reset()
        obs = obs["policy"]  # (num_envs, obs_dim), on GPU
        ep_return = torch.zeros(num_envs, device=device)
        ep_len = torch.zeros(num_envs, device=device)

        for step in range(init_step, args_cli.total_steps):
            with torch.no_grad():
                if agent is None:  # placeholder: random actions
                    act = 2 * torch.rand(num_envs, act_dim, device=device) - 1
                else:
                    act = agent.get_action(obs, explore=True)

            next_obs, rew, terminated, truncated, info = env.step(act)
            next_obs = next_obs["policy"]

            # Envs auto-reset: for envs where (terminated | truncated), next_obs is already the
            # first obs of the NEW episode. Bootstrap mask must use `terminated` only (time-limit
            # truncation is not a true terminal state).
            if buffer is not None:
                buffer.add(obs, act, rew, next_obs, terminated.float())
                if len(buffer) > 10_000:
                    stats = agent.update(buffer, 256)
                    if step % args_cli.log_every == 0:
                        for k, v in stats.items():
                            writer.add_scalar(f"train/{k}", v.item(), step)

            # episode logging
            ep_return += rew
            ep_len += 1
            done = terminated | truncated
            if done.any():
                mean_ret = ep_return[done].mean().item()
                print(f"step {step:>8d}  mean return of finished eps: {mean_ret:.2f}")
                writer.add_scalar("episode/return", mean_ret, step)
                writer.add_scalar("episode/length", ep_len[done].mean().item(), step)
                writer.add_scalar("episode/terminated_frac", terminated[done].float().mean().item(), step)
                ep_return[done] = 0.0
                ep_len[done] = 0.0

            obs = next_obs

            if step > 0 and step % args_cli.save_step == 0:
                agent.save("/home/adminalp/Desktop/RL/ckpt/ddpg/last.pth", step)

            if step > 0 and step % args_cli.keep_step == 0:
                agent.save("/home/adminalp/Desktop/RL/ckpt/ddpg/" + str(step) + ".pth", step)

        writer.close()
        env.close()


if __name__ == "__main__":
    main()
