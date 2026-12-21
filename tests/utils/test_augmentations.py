"""Tests for instanseg.utils.augmentations"""

import numpy as np
import pytest
import torch

pytest.importorskip("monai")

from instanseg.utils.augmentations import Augmentations


class TestToTensor:
    """Tests for Augmentations.to_tensor"""

    def test_labels_are_renumbered_without_modifying_the_input(self):
        image = np.random.randint(0, 255, (1, 32, 32), dtype=np.uint8)
        labels = np.zeros((32, 32), dtype=np.int32)
        labels[2:6, 2:6] = 40
        labels[10:14, 10:14] = 7
        original = labels.copy()

        _, out = Augmentations().to_tensor(image, labels)

        assert np.array_equal(labels, original)
        assert out.dtype == torch.int32
        assert out.shape == (1, 32, 32)
        assert out.unique().tolist() == [0, 1, 2]

    def test_labels_marked_missing_are_passed_through(self):
        image = np.random.randint(0, 255, (1, 32, 32), dtype=np.uint8)
        labels = np.zeros((2, 32, 32), dtype=np.int32)
        labels[0, 2:6, 2:6] = 40
        labels[1] = -1

        _, out = Augmentations().to_tensor(image, labels)

        assert out[0].unique().tolist() == [0, 1]
        assert (out[1] == -1).all()
