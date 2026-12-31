"""CPU checks of our own networks and statistics."""
import numpy as np
import torch

from tba.imagine import FEATURES, Imagination, WorldModel
from tba.sac import SAC
from tba.stats import bootstrap, wilson


def test_world_model_starts_as_nothing_changes():
    w = WorldModel(width=64, layers=1).eval()
    f, s, a = torch.randn(2, 32, FEATURES), torch.randn(2, 8), torch.randn(2, 10, 7)
    f2, s2 = w(f, s, a)
    assert torch.equal(f, f2) and torch.equal(s, s2)


def test_scores_have_one_number_per_suggestion():
    im = Imagination(5).eval()
    look = type("L", (), dict(features=torch.randn(3, 32, FEATURES), state=torch.randn(3, 8)))
    for mode in ("imagine", "judge"):
        assert im.score(mode, look, torch.randn(3, 8, 10, 7), [0, 1, 4]).shape == (3, 8)


def test_sac_learns_a_toy_problem():
    """Reward is high when the mean of the action is high. After training the policy must know that."""
    torch.manual_seed(0)
    agent, before = SAC(4, device="cpu", gamma=0.0), None
    o = torch.randn(256, 4)
    before = agent.act(o, best=True)[0].mean().item()
    for _ in range(300):
        a = torch.rand(256, 70) * 2 - 1
        agent.update(o, a, a.mean(1) * 5, o, torch.ones(256))
    assert agent.act(o, best=True)[0].mean().item() > before + 0.2


def test_statistics():
    lo, hi = wilson(50, 100)
    assert abs(lo - 0.404) < 0.002 and abs(hi - 0.596) < 0.002
    m, lo, hi = bootstrap(np.r_[np.ones(50), np.zeros(50)])
    assert m == 0.5 and 0.39 < lo < 0.42 and 0.58 < hi < 0.61
