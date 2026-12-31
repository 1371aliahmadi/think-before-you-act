"""Loads the trained world model and judges."""
import torch

from tba.imagine import Imagination
from tba.starts import ROOT, tasks


def imagination():
    im = Imagination(len(tasks())).cuda().eval()
    im.load_state_dict(torch.load(f"{ROOT}/runs/imagination.pt", weights_only=True))
    return im
