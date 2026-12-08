import gymnasium as gym
import torch
import argparse
from td3 import ReplayBuffer
import os


parser = argparse.ArgumentParser()
parser.add_argument("--num_envs", type=int, default=8)
parser.add_argument("--algo", type=str, default="td3", choices=["ddpg", "td3"])
parser.add_argument("--total_steps", type=int, default=500_000)  # env steps (each one steps all envs)
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--save_step", type=int, default=1000)
parser.add_argument("--keep_step", type=int, default=4000)
parser.add_argument("--resume", action="store_true")
parser.add_argument("--log_every", type=int, default=100)
parser.add_argument("--show", action="store_true")


def to_t(x): return torch.as_tensor(x, dtype=torch.float32, device="cuda")

task = "LunarLander-v3"


def main():
    args = parser.parse_args()
    if args.algo == "td3":
        from td3 import TD3 as Policy
        net = "td3"
    elif args.algo == "ddpg":
        from ddpg import DDPG as Policy
        net = "ddpg"

    ckpt_dir = os.path.join("/home/adminalp/Desktop/RL/ckpt", task, net)
    os.makedirs(ckpt_dir, exist_ok=True)
    # continuous=True gives a Box action space, which is what DDPG/TD3 need
    if not args.show:
        env = gym.make_vec(task, continuous=True, num_envs=args.num_envs, vectorization_mode="sync")  # render_mode=None for fast training
    else:
        env = gym.make_vec(task, continuous=True, render_mode="human", num_envs=args.num_envs, vectorization_mode="sync")  # render_mode=None for fast training

    obs_dim, act_dim = env.single_observation_space.shape[0], env.single_action_space.shape[0]

    policy = Policy(obs_dim, act_dim, "cuda")
    buffer = ReplayBuffer(obs_dim, act_dim, 1_000_000, "cuda")

    sum_reward = torch.zeros(args.num_envs, device="cuda")
    prev_done = torch.zeros(args.num_envs, dtype=torch.bool, device="cuda")
    obs, info = env.reset(seed=0)
    obs = to_t(obs)

    init_step = 0 
    if args.resume:
        # +1: the checkpoint was saved after that step had finished
        init_step = policy.load(os.path.join(ckpt_dir, "last.pth")) + 1

    for step in range(init_step, args.total_steps):

        if len(buffer) < 10_000:
            action = env.action_space.sample()
        else:
            with torch.no_grad():
                action = policy.get_action(obs, explore=True).cpu().numpy()
        next_obs, reward, terminated, truncated, info = env.step(action)

        next_obs = to_t(next_obs)
        reward = to_t(reward)
        terminated = torch.as_tensor(terminated, device="cuda")
        done = terminated | torch.as_tensor(truncated, device="cuda")   # bool

        valid = ~prev_done
        #warmup, add 10k obs into the buffer
        buffer.add(obs[valid],to_t(action)[valid],reward[valid],next_obs[valid],terminated[valid].float())
        if len(buffer) > 10_000:
            policy.update(buffer, 256)
        
        sum_reward += reward

        if done.any():
            mean_ret = sum_reward[done].mean().item()
            print(f"step {step:>8d}  mean return of finished eps: {mean_ret:.2f}")
            sum_reward[done] = 0.0
            
        prev_done = done
        obs = next_obs

        


        if step > 0 and step % args.save_step == 0:
            policy.save(os.path.join(ckpt_dir, "last.pth"), step)

        if step > 0 and step % args.keep_step == 0:
            policy.save(os.path.join(ckpt_dir, f"{step}.pth"), step)
    env.close()

if __name__ == "__main__":
    main()