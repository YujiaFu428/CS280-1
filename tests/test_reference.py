"""Small shape and gradient checks; run inside an environment with PyTorch."""

import unittest

import torch
from torch.utils.data import Dataset

from reference.robust_tpavi import (
    NegativePairDataset,
    PairSimilarityHead,
    pair_similarity_loss,
)


class TinyPositiveDataset(Dataset):
    def __len__(self):
        return 9

    def __getitem__(self, index):
        return (
            torch.full((5, 3, 4, 4), float(index)),
            torch.ones(5, 1, 96, 64),
            torch.ones(1, 1, 4, 4),
        )


class ReferenceTests(unittest.TestCase):
    def test_one_negative_in_ten_examples(self):
        dataset = NegativePairDataset(
            TinyPositiveDataset(),
            {0: ["verified_negative.pkl"]},
            lambda _: torch.zeros(5, 1, 96, 64),
            negative_fraction=0.1,
        )
        self.assertEqual(len(dataset), 10)
        self.assertEqual(dataset[0][3].item(), 1.0)
        frames, audio, mask, label = dataset[9]
        self.assertEqual(frames.shape, (5, 3, 4, 4))
        self.assertEqual(audio.shape, (5, 1, 96, 64))
        self.assertTrue(torch.count_nonzero(mask) == 0)
        self.assertEqual(label.item(), 0.0)

    def test_similarity_shape_and_gradient(self):
        head = PairSimilarityHead(audio_dim=2, visual_dim=3)
        visual = torch.randn(10, 3, 2, 2, requires_grad=True)
        audio = torch.randn(10, 2)
        scores = head(visual, audio)
        self.assertEqual(scores.shape, (10,))
        labels = torch.tensor([1.0] * 5 + [0.0] * 5)
        loss = pair_similarity_loss(scores, labels)
        loss.backward()
        self.assertIsNotNone(visual.grad)
        self.assertIsNotNone(head.audio_projection.weight.grad)


if __name__ == "__main__":
    unittest.main()
