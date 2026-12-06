"""Play a trained actor in an Isaac Lab task: no buffer, no updates, just the policy.

Run from the IsaacLab folder with its venv active:
    cd ~/Desktop/IsaacLab && source my_venv/bin/activate
    ./isaaclab.sh -p ~/Desktop/RL/play_isaac.py --algo td3 --num_envs 16
Options:
    --checkpoint PATH   (default: ckpt/<algo>/last.pth)
    --explore           add the training exploration noise (default: deterministic actor)
    --real_time         slow down to real time (otherwise runs as fast as it can)
    --max_steps N       stop after N steps (0 = until the window is closed)
    --visualizer none --headless   evaluate without a window (then --max_steps is required)
"""

import argparse
import os
import sys
import time

import gymnasium as gym
import torch

import isaaclab_tasks  # noqa: F401  (registers the Isaac-* tasks)
from isaaclab.app import add_launcher_args, launch_simulation
from isaaclab_tasks.utils import resolve_task_config, setup_preset_cli

RL_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, RL_DIR)

parser = argparse.ArgumentParser()
parser.add_argument("--task", type=str, default="Isaac-Cartpole-Direct")
parser.add_argument("--algo", type=str, default="td3", choices=["ddpg", "td3"])
parser.add_argument("--checkpoint", type=str, default=None)
parser.add_argument("--num_envs", type=int, default=16)
parser.add_argument("--explore", action="store_true")
parser.add_argument("--real_time", action="store_true")
parser.add_argument("--max_steps", type=int, default=0)
parser.add_argument("--seed", type=int, default=1)  # different from training's default 0
parser.add_argument("--env_spacing", type=float, default=10)  # override the task's spacing (Cartpole: 4.0 m)
add_launcher_args(parser)
parser.set_defaults(visualizer=["kit"])  # open the viewer window by default
args_cli, hydra_args = setup_preset_cli(parser)
sys.argv = [sys.argv[0]] + hydra_args

if args_cli.algo == "td3":
    from td3 import Actor  # noqa: E402
else:
    from ddpg import Actor  # noqa: E402


def main():
    torch.manual_seed(args_cli.seed)
    env_cfg, _ = resolve_task_config(args_cli.task, "")
    ckpt_path = args_cli.checkpoint or os.path.join(RL_DIR, "ckpt", args_cli.algo, "last.pth")

    with launch_simulation(env_cfg, args_cli):
        env_cfg.scene.num_envs = args_cli.num_envs
        if args_cli.device is not None:
            env_cfg.sim.device = args_cli.device
        env_cfg.seed = args_cli.seed
        env_cfg.scene.env_spacing = args_cli.env_spacing

        env = gym.make(args_cli.task, cfg=env_cfg)
        device = env.unwrapped.device
        num_envs = env.unwrapped.num_envs
        obs_dim = env.unwrapped.single_observation_space["policy"].shape[0]
        act_dim = env.unwrapped.single_action_space.shape[0]
        step_dt = env.unwrapped.step_dt

        # Only the actor is needed to act. The checkpoint holds everything; we take the "actor" entry.
        actor = Actor(obs_dim, act_dim, 256).to(device)
        ckpt = torch.load(ckpt_path, map_location=device)
        actor.load_state_dict(ckpt["actor"])
        actor.eval()
        print(f"[INFO] loaded {ckpt_path} (trained {ckpt.get('step', '?')} steps), "
              f"num_envs={num_envs}, explore={args_cli.explore}")

        obs, _ = env.reset()
        obs = obs["policy"]
        ep_return = torch.zeros(num_envs, device=device)
        all_returns = []
        n_success = n_episodes = 0

        sim = env.unwrapped.sim
        step = 0
        while True:
            if args_cli.max_steps and step >= args_cli.max_steps:
                break
            if sim.visualizers and not any(v.is_running() and not v.is_closed for v in sim.visualizers):
                break  # window closed
            if not sim.visualizers and not args_cli.max_steps:
                raise SystemExit("No window: pass --max_steps N to evaluate headless.")

            t0 = time.time()
            with torch.inference_mode():
                act = actor(obs)
                if args_cli.explore:
                    act = (act + 0.1 * torch.randn_like(act)).clamp(-1, 1)
                next_obs, rew, terminated, truncated, info = env.step(act)
            obs = next_obs["policy"]

            ep_return += rew
            done = terminated | truncated
            if done.any():
                finished = ep_return[done]
                all_returns.extend(finished.tolist())
                n_episodes += int(done.sum())
                n_success += int(truncated[done].sum())  # survived the whole episode (timeout, not out of bounds)
                print(f"step {step:>6d}  finished {int(done.sum()):>3d} eps  "
                      f"mean {finished.mean().item():6.2f}  min {finished.min().item():6.2f}  | "
                      f"overall: {n_episodes} eps, mean {sum(all_returns) / len(all_returns):6.2f}, "
                      f"reached time limit {100 * n_success / n_episodes:5.1f}%")
                ep_return[done] = 0.0

            step += 1
            if args_cli.real_time:
                time.sleep(max(0.0, step_dt - (time.time() - t0)))

        env.close()


if __name__ == "__main__":
    main()
