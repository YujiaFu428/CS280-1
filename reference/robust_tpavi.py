"""Reference building blocks for negative-pair TPAVI training.

These components do not replace the upstream TPAVI model or audio preprocessing.
See docs/integration.md for the exact integration points.
"""

from __future__ import annotations

import random
from collections.abc import Callable, Mapping, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset


class NegativePairDataset(Dataset):
    """Append roughly ``negative_fraction`` verified negative clips to a positive dataset.

    ``base_dataset`` must return ``(frames, log_mel, masks)`` for training.
    ``negative_audio_by_index`` maps a base-dataset index to one or more
    *preprocessed* audio paths known not to match anything visible in that clip.
    ``load_negative_audio`` must return a tensor shaped like the base audio.
    A fourth item, the clip-level correspondence label (1 or 0), is returned.
    """

    def __init__(
        self,
        base_dataset: Dataset,
        negative_audio_by_index: Mapping[int, Sequence[str]],
        load_negative_audio: Callable[[str], torch.Tensor],
        negative_fraction: float = 0.10,
        seed: int = 42,
    ) -> None:
        if not 0 <= negative_fraction < 1:
            raise ValueError("negative_fraction must be in [0, 1)")

        self.base_dataset = base_dataset
        self.load_negative_audio = load_negative_audio
        base_size = len(base_dataset)
        candidates = sorted(negative_audio_by_index)
        if any(index < 0 or index >= base_size for index in candidates):
            raise ValueError("negative audio index is outside base_dataset")
        if any(not negative_audio_by_index[index] for index in candidates):
            raise ValueError("each negative candidate needs at least one path")

        # If P positive clips are retained, N / (P + N) ~= negative_fraction.
        negative_count = round(base_size * negative_fraction / (1 - negative_fraction))
        if negative_count > len(candidates):
            raise ValueError(
                f"need {negative_count} eligible negative clips, got {len(candidates)}"
            )

        rng = random.Random(seed)
        selected = rng.sample(candidates, negative_count)
        self.negative_examples = [
            (index, rng.choice(tuple(negative_audio_by_index[index])))
            for index in selected
        ]

    def __len__(self) -> int:
        return len(self.base_dataset) + len(self.negative_examples)

    def __getitem__(self, index: int):
        positive_count = len(self.base_dataset)
        if index < 0 or index >= len(self):
            raise IndexError(index)
        if index < positive_count:
            frames, log_mel, masks = self.base_dataset[index]
            return frames, log_mel, masks, torch.tensor(1.0)

        base_index, negative_audio_path = self.negative_examples[index - positive_count]
        frames, original_audio, masks = self.base_dataset[base_index]
        negative_audio = self.load_negative_audio(negative_audio_path)
        if not torch.is_tensor(negative_audio) or negative_audio.shape != original_audio.shape:
            raise ValueError("negative audio must be a tensor with the original audio shape")
        return frames, negative_audio, torch.zeros_like(masks), torch.tensor(0.0)


class PairSimilarityHead(nn.Module):
    """Whole-frame cosine similarity from the final visual map and audio feature.

    For the official PVT + VGGish TPAVI baseline, the expected shapes are
    visual ``[B*5, 512, 7, 7]`` and audio ``[B*5, 128]``.
    """

    def __init__(self, audio_dim: int = 128, visual_dim: int = 512) -> None:
        super().__init__()
        self.audio_projection = nn.Linear(audio_dim, visual_dim)

    def forward(self, visual_f4: torch.Tensor, audio_feature: torch.Tensor) -> torch.Tensor:
        if visual_f4.ndim != 4 or audio_feature.ndim != 2:
            raise ValueError("expected visual [N,C,H,W] and audio [N,D]")
        if visual_f4.shape[0] != audio_feature.shape[0]:
            raise ValueError("visual and audio batch dimensions must match")
        if visual_f4.shape[1] != self.audio_projection.out_features:
            raise ValueError("visual channels do not match visual_dim")
        if audio_feature.shape[1] != self.audio_projection.in_features:
            raise ValueError("audio features do not match audio_dim")

        visual_vector = F.adaptive_avg_pool2d(visual_f4, 1).flatten(1)
        audio_vector = self.audio_projection(audio_feature)
        return F.cosine_similarity(visual_vector, audio_vector, dim=1)


def pair_similarity_loss(
    pair_logits: torch.Tensor, labels_per_frame: torch.Tensor
) -> torch.Tensor:
    """BCE(sigmoid(cosine_similarity), pair label), averaged over frames."""
    if pair_logits.ndim != 1 or labels_per_frame.shape != pair_logits.shape:
        raise ValueError("logits and labels must both have shape [B*T]")
    return F.binary_cross_entropy_with_logits(
        pair_logits, labels_per_frame.to(dtype=pair_logits.dtype)
    )
