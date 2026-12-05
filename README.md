# RL from scratch

A personal playground where I implement reinforcement learning algorithms **from scratch**, just for fun.

I'm not trying to beat Stable-Baselines3 or RSL-RL. I want to understand what's going on under the hood: write every buffer, network and loss myself, break things, and work out why they broke. The comments in the code are mostly notes to myself about the gotchas I hit (e.g. why `@torch.no_grad()` matters in `get_action` and `soft_update`).

Everything is plain PyTorch. Environments come from [Isaac Lab](https://github.com/isaac-sim/IsaacLab).

## What's here

| File | What it is |
|------|------------|
| `ddpg.py` | DDPG from scratch: replay buffer, actor, critic, target networks, soft updates |
| `train_isaac.py` | Training script for an off-policy agent on an Isaac Lab task (work in progress) |
| `test_isaac_cpu.py` | Smoke test: runs an Isaac Lab task on CPU physics and pushes transitions through the replay buffer |

## Status

- [x] DDPG implementation
- [ ] Verify training on Isaac Lab (Cartpole first)
- [ ] TD3
- [ ] SAC
- [ ] ...whatever looks fun next

## Running

Run from the Isaac Lab folder with its venv active:

```bash
cd ~/Desktop/IsaacLab && source my_venv/bin/activate

# smoke test (CPU physics)
./isaaclab.sh -p ~/Desktop/RL/test_isaac_cpu.py --headless

# training
./isaaclab.sh -p ~/Desktop/RL/train_isaac.py --task Isaac-Cartpole-Direct --num_envs 64 --headless
```

## Disclaimer

This is a learning project. The code may be buggy, slow or just wrong. If you want reliable implementations, use a proper library.
