"""SAC, a reinforcement learning method, for one job: choose SmolVLA's starting noise (idea: DSRL, Wagenmaker et al. 2025).

SmolVLA stays frozen. Its movement depends on the noise it starts from, so choosing the noise means choosing the movement.
Observation: image features (one average per camera) + robot state. Action: the 10 x 7 noise numbers of the moves that are done.
Reward: 1 for the look that ends in success, else 0.
"""
import copy
import math

import torch
import torch.nn.functional as F
from torch import nn

ACT, SCALE = 70, 2.0  # noise numbers stay between -2 and 2


def mlp(i, o, width=512):
    return nn.Sequential(nn.Linear(i, width), nn.LayerNorm(width), nn.Tanh(), nn.Linear(width, width), nn.ReLU(), nn.Linear(width, o))


class SAC:
    def __init__(self, obs, gamma=0.98, lr=3e-4, target_entropy=0.5 * ACT, device="cuda"):
        self.actor = mlp(obs, 2 * ACT).to(device)
        nn.init.zeros_(self.actor[-1].weight)  # start: mean 0, noise of about normal size
        nn.init.zeros_(self.actor[-1].bias)
        self.critics = nn.ModuleList(mlp(obs + ACT, 1) for _ in range(2)).to(device)
        self.slow = copy.deepcopy(self.critics)
        self.log_alpha = torch.tensor(math.log(0.01), device=device, requires_grad=True)
        self.opt_a = torch.optim.Adam(self.actor.parameters(), lr)
        self.opt_c = torch.optim.Adam(self.critics.parameters(), lr)
        self.opt_t = torch.optim.Adam([self.log_alpha], lr)
        self.gamma, self.target_entropy = gamma, target_entropy

    def parts(self):
        return dict(actor=self.actor, critics=self.critics, slow=self.slow, opt_a=self.opt_a, opt_c=self.opt_c, opt_t=self.opt_t)

    def dump(self):
        return dict(alpha=self.log_alpha.detach().clone(), **{k: v.state_dict() for k, v in self.parts().items()})

    def load(self, saved):
        with torch.no_grad():
            self.log_alpha.copy_(saved["alpha"])
        for k, v in self.parts().items():
            v.load_state_dict(saved[k])

    def act(self, o, best=False):
        """Policy: a normal distribution squeezed into (-1, 1). Returns the action and its log probability."""
        mean, log_std = self.actor(o).chunk(2, -1)
        std = (log_std.clamp(-4, 1) - 0.6).exp()
        u = mean if best else mean + std * torch.randn_like(mean)
        logp = (-0.5 * ((u - mean) / std) ** 2 - std.log() - 0.5 * math.log(2 * math.pi)
                - 2 * (math.log(2) - u - F.softplus(-2 * u))).sum(-1)
        return torch.tanh(u), logp

    def q(self, nets, o, a):
        x = torch.cat([o, a], -1)
        return torch.stack([c(x)[:, 0] for c in nets])

    def update(self, o, a, r, o2, done):
        alpha = self.log_alpha.exp().detach()
        with torch.no_grad():  # value of the next look: the more careful of two critics
            a2, _ = self.act(o2)
            target = (r + self.gamma * (1 - done) * self.q(self.slow, o2, a2).min(0).values).clamp(0, 1)  # a chance of success: never above 1
        loss_c = ((self.q(self.critics, o, a) - target) ** 2).mean()
        self.opt_c.zero_grad(), loss_c.backward(), self.opt_c.step()
        new, logp = self.act(o)
        loss_a = (alpha * logp - self.q(self.critics, o, new).min(0).values).mean()
        self.opt_a.zero_grad(), loss_a.backward(), self.opt_a.step()
        loss_t = -(self.log_alpha * (logp.detach() + self.target_entropy)).mean()
        self.opt_t.zero_grad(), loss_t.backward(), self.opt_t.step()
        with torch.no_grad():
            for s, c in zip(self.slow.parameters(), self.critics.parameters()):
                s.lerp_(c, 0.005)
        return dict(critic_loss=loss_c.item(), q=target.mean().item(), alpha=alpha.item(), entropy=-logp.mean().item())


def observation(features, state, im):
    """(B, 32, 960) and (B, 8) -> (B, 1928): one average per camera, plus the robot state."""
    f = im.scale(features)
    return torch.cat([f[:, :16].mean(1), f[:, 16:].mean(1), state], -1)
