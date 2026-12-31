"""World model and judges, written by us: small transformers on SmolVLA's own image features.

World model: features and robot state now + the next 10 actions -> features and robot state 10 steps later.
Judge:       features, robot state, task -> chance that this episode will succeed.
Direct judge (robot E): the same network as the judge, but it also sees the 10 actions and never imagines.
"""
import torch
from torch import nn

FEATURES, PLACES, STATE, ACTION, HORIZON = 960, 32, 8, 7, 10


def trunk(width, layers):
    layer = nn.TransformerEncoderLayer(width, nhead=width // 64, dim_feedforward=4 * width, dropout=0.1,
                                       activation="gelu", batch_first=True, norm_first=True)
    return nn.TransformerEncoder(layer, layers, norm=nn.LayerNorm(width), enable_nested_tensor=False)


class Tokens(nn.Module):
    """Turns every input into a row of tokens of the same width, each with a learned place."""

    def __init__(self, width, with_actions, n_tasks=0):
        super().__init__()
        self.image = nn.Linear(FEATURES, width)
        self.state = nn.Linear(STATE, width)
        self.action = nn.Linear(ACTION, width) if with_actions else None
        self.task = nn.Embedding(n_tasks, width) if n_tasks else None
        n = PLACES + 1 + (HORIZON if with_actions else 0) + (1 if n_tasks else 0)
        self.place = nn.Parameter(torch.randn(1, n, width) * 0.02)

    def forward(self, features, state, actions=None, task=None):
        row = [self.image(features), self.state(state)[:, None]]
        if self.action is not None:
            row.append(self.action(actions))
        if self.task is not None:
            row.append(self.task(task)[:, None])
        return torch.cat(row, 1) + self.place


class WorldModel(nn.Module):
    def __init__(self, width=256, layers=6):
        super().__init__()
        self.tokens = Tokens(width, with_actions=True)
        self.trunk = trunk(width, layers)
        self.image_out, self.state_out = nn.Linear(width, FEATURES), nn.Linear(width, STATE)
        for out in (self.image_out, self.state_out):  # start as "nothing changes"
            nn.init.zeros_(out.weight)
            nn.init.zeros_(out.bias)

    def forward(self, features, state, actions):
        h = self.trunk(self.tokens(features, state, actions))
        return features + self.image_out(h[:, :PLACES]), state + self.state_out(h[:, PLACES])


class Judge(nn.Module):
    def __init__(self, n_tasks, with_actions=False, width=256, layers=4):
        super().__init__()
        self.tokens = Tokens(width, with_actions, n_tasks)
        self.trunk = trunk(width, layers)
        self.out = nn.Linear(width, 1)

    def forward(self, features, state, task, actions=None):
        """Returns the logit; sigmoid(logit) is the chance of success."""
        return self.out(self.trunk(self.tokens(features, state, actions, task)).mean(1))[:, 0]


class Imagination(nn.Module):
    """World model + judge + direct judge + the numbers that bring image features to mean 0 and size 1."""

    def __init__(self, n_tasks):
        super().__init__()
        self.world, self.judge = WorldModel(), Judge(n_tasks)
        self.direct = Judge(n_tasks, with_actions=True)
        self.register_buffer("mean", torch.zeros(FEATURES))
        self.register_buffer("std", torch.ones(FEATURES))

    def scale(self, features):
        return (features.float() - self.mean) / self.std

    @torch.no_grad()
    def score(self, mode, look, actions, task):
        """actions (B, N, 10, 7) -> scores (B, N)."""
        B, N = actions.shape[:2]
        rep = lambda x: x.repeat_interleave(N, 0)
        f, s, a = rep(self.scale(look.features)), rep(look.state), actions.flatten(0, 1)
        task = rep(torch.as_tensor(task, device=f.device))
        if mode == "imagine":
            f, s = self.world(f, s, a)
            return self.judge(f, s, task).view(B, N)
        return self.direct(f, s, task, a).view(B, N)


def millions(module):
    return sum(p.numel() for p in module.parameters()) / 1e6
