# DDPG RL implementation

import torch
import torch.nn as nn
import copy

class ReplayBuffer:
    def __init__(self, obs_dim, act_dim, capacity, device="cuda"):
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.capacity = capacity
        self.obs = torch.zeros(capacity, obs_dim).to(device)
        self.rew = torch.zeros(capacity, 1).to(device)
        self.act = torch.zeros(capacity, act_dim).to(device)
        self.next_obs = torch.zeros(capacity, obs_dim).to(device)
        self.done = torch.zeros(capacity, 1).to(device)
        self.ptr = 0
        self.size = 0

    def add(self, obs, act, rew, next_obs, done):
        # Obs has shape (N,obs_dim), and I have to fill the buffer in N position, so use arange
        # rew and done have shape (N,), so unsqueeze to get (N,1)
        n=obs.shape[0]
        idx = (self.ptr + torch.arange(n)) % self.capacity
        self.obs[idx] = obs
        self.act[idx] = act
        self.rew[idx] = rew.unsqueeze(-1)
        self.next_obs[idx] = next_obs
        self.done[idx] = done.unsqueeze(-1)
        self.ptr = (idx[-1] + 1) % self.capacity
        self.size = min(self.size+n, self.capacity)
    

    def sample(self, batch_size):
        idx = torch.randint(0,self.size,(batch_size,))
        obs = self.obs[idx]
        rew = self.rew[idx]
        act = self.act[idx]
        next_obs = self.next_obs[idx]
        done = self.done[idx]

        return (obs,act,rew,next_obs,done)

    def __len__(self):
        return self.size

class Actor(nn.Module):
    def __init__(self, obs_dim, act_dim, hidden_dim):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(obs_dim,hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim,hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim,act_dim),
            nn.Tanh()
        )

    def forward(self, obs):
        return self.model(obs)

class Critic(nn.Module):
    def __init__(self, obs_dim, act_dim, hidden_dim):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(obs_dim + act_dim,hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim,hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim,1)
        )

    def forward(self, obs, act):
        return self.model(torch.cat([obs,act], dim=1))

class DDPG:
    def __init__(self, obs_dim, act_dim, device="cuda"):
        self.actor = Actor(obs_dim,act_dim,hidden_dim=256).to(device)
        self.target_actor = copy.deepcopy(self.actor)
        self.critic = Critic(obs_dim, act_dim, hidden_dim=256).to(device)
        self.target_critic = copy.deepcopy(self.critic)
        self.act_optim = torch.optim.AdamW(self.actor.parameters(), lr=1e-3)
        self.cri_optim = torch.optim.AdamW(self.critic.parameters(), lr=1e-3)
        self.gamma = 0.99
        self.device = device

    # Here also no_grad because we don't call backward on this... So we don't waste memory
    # ALSO (the important problem), we use this get_action() to get the action, and then we will save it in the buffer, so we will have a graph into the buffer. This act here will have connctions
    # to the self.actor, and those will be in the buffer. When I'll call update, i'll get samples from this and the critic loss uses the act inside the buffer to compute the loss. Usually this is ok
    # becase the actions have no require_grad, but now act will have a graph also to the self.actor, so it will backprop also into the actor!! (which is fine because we call self.act_optim.zero_grad()).
    # The main real problems are:
    # - memory leak
    # - error on a double backward on the same act from the buffer. The first backward free the "info" on that act, then if act is again sampled and I call again backward on it, this won't have any info
    #   attached, so it will crash. (Note that the backward is called by critic_loss.backward(), which uses act...)
    # Solution, use no_grad, so act will be a normal tensor without require grads...
    @torch.no_grad()
    def get_action(self,obs,explore=True, noise_std=0.1):
        act = self.actor(obs)
        if explore:
            act += torch.randn_like(act) * noise_std
        return act.clamp(-1,1)

    def update(self, buffer, batch_size):
        batch = buffer.sample(batch_size)

        
        critic_loss = self.compute_loss_critic(batch)
        self.cri_optim.zero_grad()
        critic_loss.backward()
        self.cri_optim.step()

        # We have to do them separate, because the actor loss also put .grad of the critic params, but we only want to change the actor's params...
        # So the actor_loss.backward() will also place the .grad in the critic, but in the next run we will run self.cri_optim.zero_grad(), so it's ok
        actor_loss = self.compute_loss_actor(batch)
        self.act_optim.zero_grad()
        actor_loss.backward()
        self.act_optim.step()

        self.soft_update(self.actor, self.target_actor)
        self.soft_update(self.critic, self.target_critic)

        # Returned as detached tensors (no .item() here): .item() forces a GPU sync, so the caller
        # only converts them when it actually logs. q_mean = mean Q of the actor's actions.
        return {
            "critic_loss": critic_loss.detach(),
            "actor_loss": actor_loss.detach(),
            "q_mean": -actor_loss.detach(),
        }

    def compute_loss_actor(self, batch):
        # we have to put -, because we use adam that minimize, since we want to maximize the reward, we minimize the negative (is the same thing)
        return -self.critic(batch[0],self.actor(batch[0])).mean()

    def compute_loss_critic(self, batch):
        obs,act,rew,next_obs,done = batch 
        with torch.no_grad():
            #Need no_grad so that the target won't get an update, duringg the critic update
            target = rew + self.gamma * (1-done) * self.target_critic(next_obs, self.target_actor(next_obs))
        return ((self.critic(obs,act) - target)**2).mean()

    # Why I need no_grad here: the deepcopy of the target network also copies the require_grad=True.
    # When a require_grad is true, torch keeps in memory the "chain" of operation, so that when you call backward I can compute .grad. But in this case we don't want to compute
    # backward on this, so it's a waste of memory!!! ALSO: In this case, in should creash, since torch doesn't allow to change the params in place when require_grad is True!
    @torch.no_grad()
    def soft_update(self, net, target_net, tau=0.005):
        for p, tp in zip(net.parameters(), target_net.parameters()):
            # this does tp * (1-0.005) + p * 0.005
            tp.mul_(1 - tau).add_(tau * p)

    def save(self, path, step):
        torch.save(
            {
                "actor": self.actor.state_dict(),
                "critic": self.critic.state_dict(),
                "target_actor": self.target_actor.state_dict(),
                "target_critic": self.target_critic.state_dict(),
                "act_optim": self.act_optim.state_dict(),
                "cri_optim": self.cri_optim.state_dict(),
                "step": step,
            },
            path
        )

    def load(self, path):
        ckpt = torch.load(path, map_location=self.device)
        self.actor.load_state_dict(ckpt["actor"])
        self.critic.load_state_dict(ckpt["critic"])
        self.target_critic.load_state_dict(ckpt["target_critic"])
        self.target_actor.load_state_dict(ckpt["target_actor"])
        self.act_optim.load_state_dict(ckpt["act_optim"])
        self.cri_optim.load_state_dict(ckpt["cri_optim"])
        return ckpt["step"]