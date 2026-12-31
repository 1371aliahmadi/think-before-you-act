"""Two checks everything else depends on: our SmolVLA equals LeRobot's, and restore is exact."""
import numpy as np
import pytest
import torch

from tba.policy import Policy
from tba.sim import LiberoSim


@pytest.fixture(scope="module")
def sim():
    return LiberoSim("libero_object", 0)


@pytest.fixture(scope="module")
def policy():
    return Policy()


def test_same_as_lerobot(sim, policy):
    from lerobot.policies.factory import make_pre_post_processors
    from huggingface_hub import snapshot_download
    from tba.policy import CHECKPOINT, REVISION

    obs = sim.reset(3)
    noise = policy.noise([7], 1)
    ours = policy.to_robot(policy.suggest(policy.look([obs], [sim.language]), noise))[0, 0]
    pre, post = make_pre_post_processors(policy.cfg, pretrained_path=snapshot_download(CHECKPOINT, revision=REVISION))
    # Divide on the GPU like our code: CPU and GPU differ by 6e-8, which the low-precision model turns into 0.01.
    chw = lambda im: torch.from_numpy(im).cuda().permute(2, 0, 1).float() / 255.0
    batch = pre({"observation.images.image": chw(obs["image"]), "observation.images.image2": chw(obs["wrist"]),
                 "observation.state": torch.from_numpy(obs["state"]).cuda(), "task": sim.language})
    policy.policy.reset()
    theirs = post(policy.policy.predict_action_chunk(batch, noise=noise[0].cuda()))[0].cpu().numpy()
    assert np.abs(ours - theirs).max() == 0


def test_eight_equal_one_by_one(sim, policy):
    obs = sim.reset(3)
    noise = policy.noise([7], 8)
    together = policy.suggest(policy.look([obs], [sim.language]), noise)
    alone = torch.cat([policy.suggest(policy.look([obs], [sim.language]), noise[:, i:i + 1]) for i in range(8)], 1)
    assert (together - alone).abs().max() < 1e-2


def test_restore_is_exact(sim):
    rng = np.random.default_rng(0)
    sim.reset(5)
    moves = np.clip(rng.normal(size=(40, 7)), -1, 1)
    for a in moves[:20]:
        sim.step(a)
    saved = sim.save()
    first = [sim.step(a)[0] for a in moves[20:]]
    end = sim.env.get_sim_state()
    sim.restore(saved)
    again = [sim.step(a)[0] for a in moves[20:]]
    assert np.abs(end - sim.env.get_sim_state()).max() < 1e-9  # physics
    for x, y in zip(first, again):
        assert np.abs(x["state"] - y["state"]).max() < 1e-9
        assert (x["image"] == y["image"]).all() and (x["wrist"] == y["wrist"]).all()
