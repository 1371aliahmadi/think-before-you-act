"""SmolVLA (LeRobot, Apache-2.0) with one change: look once, then suggest N movements from that one look."""
from dataclasses import dataclass

import numpy as np
import torch
from huggingface_hub import snapshot_download
from safetensors.torch import load_file

CHECKPOINT = "HuggingFaceVLA/smolvla_libero"
REVISION = "6721902bc4d61e50a3bfdb11dfb4cb626f05d102"
N_ACTION = 7


@dataclass
class Look:
    """What one look at the cameras gives: the memory of the big model and the image features."""
    cache: object          # keys and values of the image, sentence and robot state
    pad: torch.Tensor      # (B, L) which places of the prefix are real
    features: torch.Tensor  # (B, 32, 960) image features: 2 cameras x 4 x 4 places
    state: torch.Tensor    # (B, 8) normalised robot state


class Policy:
    def __init__(self, path=CHECKPOINT, device="cuda"):
        from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
        from transformers import AutoTokenizer

        folder = snapshot_download(path, revision=REVISION) if path == CHECKPOINT else path
        self.policy = SmolVLAPolicy.from_pretrained(folder).to(device).eval()
        self.model, self.cfg, self.device = self.policy.model, self.policy.config, device
        self.tok = AutoTokenizer.from_pretrained(self.cfg.vlm_model_name)
        norm = load_file(f"{folder}/policy_preprocessor_step_5_normalizer_processor.safetensors")
        get = lambda k: norm[k].float().to(device)
        self.s_mean, self.s_std = get("observation.state.mean"), get("observation.state.std")
        self.a_mean, self.a_std = get("action.mean"), get("action.std")

    @torch.no_grad()
    def look(self, obs: list, sentences: list) -> Look:
        """The expensive part that is the same for 1 and for 8 suggestions: images, sentence, robot state."""
        from lerobot.policies.common.vla_utils import make_att_2d_masks

        images = []
        for key in ("image", "wrist"):
            x = torch.from_numpy(np.stack([o[key] for o in obs])).to(self.device)
            images.append(x.permute(0, 3, 1, 2).float() / 255.0)
        state = torch.from_numpy(np.stack([o["state"] for o in obs])).to(self.device)
        state = (state - self.s_mean) / (self.s_std + 1e-8)
        words = self.tok([s + "\n" for s in sentences], padding="longest", truncation=True,
                         max_length=self.cfg.tokenizer_max_length, return_tensors="pt").to(self.device)
        batch = {"observation.images.image": images[0], "observation.images.image2": images[1],
                 "observation.state": state}
        imgs, img_masks = self.policy.prepare_images(batch)
        seen, vlm = [], self.model.vlm_with_expert
        original = vlm.embed_image
        vlm.embed_image = lambda im: seen.append(original(im)) or seen[-1]  # keep the features SmolVLA computes anyway
        try:
            embs, pad, att = self.model.embed_prefix(imgs, img_masks, words["input_ids"],
                                                     words["attention_mask"].bool(), state=self.policy.prepare_state(batch))
        finally:
            del vlm.embed_image
        _, cache = vlm.forward(attention_mask=make_att_2d_masks(pad, att), position_ids=torch.cumsum(pad, dim=1) - 1,
                               past_key_values=None, inputs_embeds=[embs, None], use_cache=True)
        return Look(cache, pad, torch.cat([self._pool(f) for f in seen], 1), state)

    @staticmethod
    def _pool(f):
        """(B, 64, 960) places on an 8 x 8 grid -> (B, 16, 960) on a 4 x 4 grid."""
        side = int(f.shape[1] ** 0.5)
        grid = f.float().transpose(1, 2).reshape(f.shape[0], -1, side, side)
        return torch.nn.functional.adaptive_avg_pool2d(grid, 4).flatten(2).transpose(1, 2)

    @torch.no_grad()
    def suggest(self, look: Look, noise: torch.Tensor) -> torch.Tensor:
        """noise (B, N, 50, 32) -> normalised actions (B, N, 50, 7). Flow matching: 10 small steps from noise to actions."""
        B, N = noise.shape[:2]
        x = noise.flatten(0, 1).to(self.device, torch.float32)
        if N > 1:
            look.cache.batch_repeat_interleave(N)  # copy the memory, do not look again
        pad = look.pad.repeat_interleave(N, 0)
        steps = self.cfg.num_steps
        for i in range(steps):
            time = torch.full((B * N,), 1.0 - i / steps, device=self.device)
            v = self.model.denoise_step(prefix_pad_masks=pad, past_key_values=look.cache, x_t=x, timestep=time)
            x = x - v / steps
        return x[..., :N_ACTION].unflatten(0, (B, N))

    def to_robot(self, actions: torch.Tensor) -> np.ndarray:
        """Normalised actions -> numbers the robot understands."""
        return (actions * self.a_std + self.a_mean).cpu().numpy()

    def noise(self, seeds: list, n: int, others=1.2) -> torch.Tensor:
        """Starting noise from fixed seeds. Suggestion 0 has normal noise, the others are `others` times as large.

        Always draws 8, so suggestion 0 of a robot with 8 suggestions is the only suggestion of a robot with 1.
        """
        out = torch.stack([torch.randn(max(n, 8), self.cfg.chunk_size, self.cfg.max_action_dim,
                                       generator=torch.Generator().manual_seed(int(s))) for s in seeds])[:, :n]
        out[:, 1:] *= others
        return out
