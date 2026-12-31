"""Reads the fixed start positions of results/starts.csv."""
import json
import os

import pandas as pd

from tba.rollout import Episode

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def tasks():
    return [tuple(t) for t in json.load(open(f"{ROOT}/results/tasks.json"))["tasks"]]


def task_index():
    return {t: i for i, t in enumerate(tasks())}


def starts(name, n=None, only=None):
    """Episodes of one set. n: the first n per task. only: list of (suite, task)."""
    d = pd.read_csv(f"{ROOT}/results/starts.csv")
    d = d[d.set == name]
    out = []
    for (suite, task), g in d.groupby(["suite", "task"], sort=False):
        if only is None or (suite, task) in only:
            out += [Episode(r.suite, int(r.task), int(r.init), (float(r.dx), float(r.dy)), int(r.seed))
                    for r in g.head(n or len(g)).itertuples()]
    return out
