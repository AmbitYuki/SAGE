from __future__ import annotations

import hashlib
from typing import Sequence

import numpy as np
import torch

from ..env import taxonomy as tx


def _seeded_vector(key: str, dim: int) -> np.ndarray:
    seed = int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "little")
    return np.random.default_rng(seed).standard_normal(dim)


class AttributeTextEncoder:
    """Deterministic stand-in for the frozen text encoder f_text.

    Each label is embedded from the attribute tags of its taxonomy entry plus a small character-trigram
    component, which gives semantically related labels (e.g. seen and held-out aerial classes) nearby
    embeddings. A pretrained CLIP-style encoder can be plugged in through ``HFTextEncoder``.
    """

    def __init__(self, dim: int = 512, tag_weight: float = 1.0, ngram_weight: float = 0.25):
        self.dim = dim
        self.tag_weight = tag_weight
        self.ngram_weight = ngram_weight

    def encode_label(self, idx: int) -> np.ndarray:
        cls = tx.CLASSES[idx]
        vec = np.zeros(self.dim)
        for tag in cls.tags:
            vec += self.tag_weight * _seeded_vector("tag:" + tag, self.dim)
        vec += self.tag_weight * 1.8 * _seeded_vector("group:" + str(cls.group), self.dim)
        name = f"<{cls.name}>"
        grams = [name[i : i + 3] for i in range(len(name) - 2)]
        for g in grams:
            vec += self.ngram_weight * _seeded_vector("ng:" + g, self.dim) / np.sqrt(len(grams))
        return vec / np.linalg.norm(vec)

    def encode_all(self) -> np.ndarray:
        return np.stack([self.encode_label(i) for i in range(tx.NUM_CLASSES)]).astype(np.float32)


class HFTextEncoder:
    """Optional wrapper around a Hugging Face CLIP text tower; requires the ``transformers`` package."""

    def __init__(self, model_name: str = "openai/clip-vit-base-patch32", device: str = "cpu"):
        from transformers import CLIPModel, CLIPTokenizer

        self.tok = CLIPTokenizer.from_pretrained(model_name)
        self.model = CLIPModel.from_pretrained(model_name).to(device).eval()
        self.device = device
        self.dim = self.model.config.projection_dim

    @torch.no_grad()
    def encode_all(self) -> np.ndarray:
        prompts = [tx.prompt(n) for n in tx.CLASS_NAMES]
        inp = self.tok(prompts, padding=True, return_tensors="pt").to(self.device)
        emb = self.model.get_text_features(**inp)
        emb = torch.nn.functional.normalize(emb, dim=-1)
        return emb.cpu().numpy().astype(np.float32)


class LabelBank(torch.nn.Module):
    """Cached label embeddings t_c for the whole class set (the text encoder never runs online)."""

    def __init__(self, embeddings: np.ndarray):
        super().__init__()
        self.register_buffer("emb", torch.as_tensor(embeddings, dtype=torch.float32))
        self.register_buffer("hazard", torch.as_tensor(tx.HAZARD, dtype=torch.float32))
        self.register_buffer("seen_mask", torch.zeros(tx.NUM_CLASSES, dtype=torch.bool))
        self.seen_mask[list(tx.SEEN_IDX)] = True

    @classmethod
    def build(cls, dim: int = 512, encoder=None) -> "LabelBank":
        enc = encoder if encoder is not None else AttributeTextEncoder(dim)
        return cls(enc.encode_all())

    @property
    def dim(self) -> int:
        return int(self.emb.shape[-1])

    def numpy(self) -> np.ndarray:
        return self.emb.detach().cpu().numpy()
