import torch
import torch.nn as nn
import copy

class ReplayBuffer:
    def __init__(self, obs_dim, act_dim, capacity, device):
        self.obs = torch.zeros(capacity,obs_dim, device=device)
        self.act = torch.zeros(capacity,act_dim, device=device)
        self.rew = torch.zeros(capacity,1, device=device)
        self.done = torch.zeros(capacity,1, device=device)
        self.next_obs = torch.zeros(capacity,obs_dim, device=device)
        self.ptr = 0
        self.size = 0
        self.device = device
        self.capacity = capacity

    def add(self, obs, act, rew, next_obs, done):
        n = obs.shape[0]
        idx = (self.ptr + torch.arange(n, device=self.device)) % self.capacity
        self.obs[idx] = obs
        self.act[idx] = act
        self.rew[idx] = rew.unsqueeze(-1)
        self.next_obs[idx] = next_obs
        self.done[idx] = done.unsqueeze(-1)
        self.ptr = (self.ptr + n) % self.capacity
        self.size = min(self.size + n, self.capacity)

    def sample(self, batch_size):
        idx = torch.randint(0,self.size,(batch_size,),device=self.device)
        obs = self.obs[idx]
        act = self.act[idx]
        rew = self.rew[idx]
        done = self.done[idx]
        next_obs = self.next_obs[idx]
        return (obs,act,rew,next_obs,done)

    def __len__(self):
        return self.size

class Actor(nn.Module):
    def __init__(self, obs_dim, act_dim, hidden_dim=256):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, act_dim),
            nn.Tanh()
        )

    def forward(self, obs):
        return self.model(obs)

class Critic(nn.Module):
    def __init__(self, obs_dim, act_dim, hidden_dim=256):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear((obs_dim + act_dim), hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, obs, act):
        return self.model(torch.cat([obs,act], dim=-1))

class TD3:
    def __init__(self, obs_dim, act_dim, device):
        self.actor = Actor(obs_dim, act_dim).to(device)
        self.target_actor = copy.deepcopy(self.actor)
        self.critic_1 = Critic(obs_dim, act_dim).to(device)
        self.target_critic_1 = copy.deepcopy(self.critic_1)
        self.critic_2 = Critic(obs_dim, act_dim).to(device)
        self.target_critic_2 = copy.deepcopy(self.critic_2)
        self.act_optim = torch.optim.AdamW(self.actor.parameters(), lr=3e-4)
        self.cri_1_optim = torch.optim.AdamW(self.critic_1.parameters(), lr=3e-4)
        self.cri_2_optim = torch.optim.AdamW(self.critic_2.parameters(), lr=3e-4)
        self.total_step = 0
        self.update_rate = 2
        self.last_actor_loss = torch.tensor(0.0, device=device)
        self.device = device

    @torch.no_grad()
    def get_action(self, obs, explore=True):
        act = self.actor(obs)
        if explore:
            act = torch.clamp(act + 0.1 * torch.randn_like(act),-1,1)
        return act

    def update(self, buffer, batch_size):
        batch = buffer.sample(batch_size)

        critic_loss = self.compute_critic_loss(batch)
        self.cri_1_optim.zero_grad()
        self.cri_2_optim.zero_grad()
        critic_loss.backward()
        self.cri_1_optim.step()
        self.cri_2_optim.step()

        self.total_step += 1

        if self.total_step % self.update_rate == 0:
            actor_loss = self.compute_actor_loss(batch)
            self.act_optim.zero_grad()
            actor_loss.backward()
            self.act_optim.step()

            self.soft_update(self.actor, self.target_actor)
            self.soft_update(self.critic_1, self.target_critic_1)
            self.soft_update(self.critic_2, self.target_critic_2)
            self.last_actor_loss = actor_loss.detach()

        return {
            "critic_loss": critic_loss.detach(),
            "actor_loss": self.last_actor_loss,
            "q_mean": -self.last_actor_loss
        }

        

    def compute_actor_loss(self, batch):
        obs,_,_,_,_ = batch
        return -torch.mean(self.critic_1(obs,self.actor(obs)))

    def compute_critic_loss(self, batch, c=0.5, alow=-1, ahigh=1, gamma = 0.99):
        obs,act,rew,next_obs,done = batch
        with torch.no_grad():
            clipped_act = torch.clip(self.target_actor(next_obs) + torch.clip(0.2 * torch.randn_like(act),-c,c), alow, ahigh)
            target = rew + gamma * (1-done) * torch.min(self.target_critic_1(next_obs, clipped_act), self.target_critic_2(next_obs, clipped_act))
        return torch.mean( (self.critic_1(obs,act)-target) ** 2 + (self.critic_2(obs,act)-target) ** 2) 

    @torch.no_grad()
    def soft_update(self, net: nn.Module, tar_net: nn.Module, tau=0.005):
        for p, tp in zip(net.parameters(), tar_net.parameters()):
            tp.mul_(1-tau).add_(p*tau)

    def save(self, path, step):
        torch.save(
            {
                "actor": self.actor.state_dict(),
                "critic_1": self.critic_1.state_dict(),
                "critic_2": self.critic_2.state_dict(),
                "target_actor": self.target_actor.state_dict(),
                "target_critic_1": self.target_critic_1.state_dict(),
                "target_critic_2": self.target_critic_2.state_dict(),
                "act_optim": self.act_optim.state_dict(),
                "cri_optim_1": self.cri_1_optim.state_dict(),
                "cri_optim_2": self.cri_2_optim.state_dict(),
                "step": step,
            },
            path
        )

    def load(self, path):
        ckpt = torch.load(path, map_location=self.device)
        self.actor.load_state_dict(ckpt["actor"])
        self.critic_1.load_state_dict(ckpt["critic_1"])
        self.critic_2.load_state_dict(ckpt["critic_2"])
        self.target_critic_1.load_state_dict(ckpt["target_critic_1"])
        self.target_critic_2.load_state_dict(ckpt["target_critic_2"])
        self.target_actor.load_state_dict(ckpt["target_actor"])
        self.act_optim.load_state_dict(ckpt["act_optim"])
        self.cri_1_optim.load_state_dict(ckpt["cri_optim_1"])
        self.cri_2_optim.load_state_dict(ckpt["cri_optim_2"])
        return ckpt["step"]
