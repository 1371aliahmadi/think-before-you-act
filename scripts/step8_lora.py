"""Step 8b: learn from the picks. A small LoRA training on successful episodes of one robot (idea: Verify, Act, Distill).

python scripts/step8_lora.py D    learn from robot D (8 suggestions, world model picks)
python scripts/step8_lora.py A    control: learn from robot A's own successes, without any picking
"""
import os
import sys
import time
from dataclasses import replace

import numpy as np
import pandas as pd
import torch
from peft import LoraConfig, get_peft_model

from tba.load import imagination
from tba.policy import Policy
from tba.rollout import ROBOTS, run
from tba.starts import starts, task_index
from tba.workers import Pool

TEST = bool(os.environ.get("TEST"))
TASK, STEPS, BATCH, LR = ("libero_object", 4), 5 if TEST else 1000, 8, 1e-4
RUNS, RESULTS = ("runs/test", "runs/test") if TEST else ("runs", "results")


def examples(episodes):
    """Every look of a successful episode with the 50 moves that were really done after it."""
    out = []
    for e in episodes:
        looks = [x for x in e.log if x["actions"] is not None]
        done = np.concatenate([x["actions"] for x in looks])[:e.steps]
        for x in looks:
            a = done[x["t"]:x["t"] + 50]
            pad = np.arange(50) >= len(a)
            out.append(dict(image=x["image"], wrist=x["wrist"], state=x["raw_state"], pad=pad,
                            action=np.concatenate([a, np.zeros((50 - len(a), 7), np.float32)])))
    return out


def loss_of(policy, rows, sentence):
    img = lambda k: torch.from_numpy(np.stack([r[k] for r in rows])).cuda().permute(0, 3, 1, 2).float() / 255.0
    words = policy.tok([sentence + "\n"] * len(rows), return_tensors="pt").to("cuda")
    state = (torch.from_numpy(np.stack([r["state"] for r in rows])).cuda() - policy.s_mean) / (policy.s_std + 1e-8)
    batch = {"observation.images.image": img("image"), "observation.images.image2": img("wrist"), "observation.state": state,
             "observation.language.tokens": words["input_ids"], "observation.language.attention_mask": words["attention_mask"].bool(),
             "action": torch.from_numpy(np.stack([r["action"] for r in rows])).float().cuda(),
             "action_is_pad": torch.from_numpy(np.stack([r["pad"] for r in rows])).cuda()}
    return policy.policy.forward(batch)[0]


def add_lora(policy):
    """LoRA: keep all weights, learn a small correction (rank 16) for the query and value layers of the action expert."""
    cfg = LoraConfig(r=16, lora_alpha=16, target_modules=r".*lm_expert\..*\.(q|v)_proj")
    return get_peft_model(policy.model, cfg)


if __name__ == "__main__":
    name, begin = sys.argv[1], time.time()
    torch.manual_seed(0)
    policy, pool = Policy(), Pool(4)
    eps = [replace(e, seed=20000 + e.seed, log=[]) for e in starts("practice", n=8 if TEST else None, only=[TASK])]
    run(ROBOTS[name], eps, policy, pool, imagination(), task_index(), record=True, images=True)
    pool.send(0, "reset", *TASK, 0, (0.0, 0.0))
    sentence = pool.recv(0)[1]
    pool.close()
    good = [e for e in eps if e.success]
    rows, rng = examples(good), np.random.default_rng(0)
    print(f"robot {name}: {len(good)} of {len(eps)} episodes successful, {len(rows)} examples", flush=True)
    lora = add_lora(policy)
    params = [p for p in lora.parameters() if p.requires_grad]
    print("weights that learn: %.2f million" % (sum(p.numel() for p in params) / 1e6))
    opt, curve = torch.optim.AdamW(params, LR), []
    for step in range(STEPS):
        loss = loss_of(policy, [rows[i] for i in rng.integers(0, len(rows), BATCH)], sentence)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 10.0)
        opt.step()
        curve.append(loss.item())
    pd.DataFrame(dict(step=range(STEPS), loss=curve)).round(5).to_csv(f"{RESULTS}/step8_lora_{name}_curve.csv", index=False)
    torch.save({k: v for k, v in lora.state_dict().items() if "lora_" in k}, f"{RUNS}/lora_{name}.pt")
    print("loss first 100 / last 100 steps:", np.mean(curve[:100]).round(4), np.mean(curve[-100:]).round(4),
          "| minutes", round((time.time() - begin) / 60, 1))
