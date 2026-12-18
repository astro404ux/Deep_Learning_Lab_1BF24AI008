import unittest

import numpy as np

from gradient_check import TOLERANCE, check_gradients
from prepare_mfcc import normalize, pack
from rnn_numpy import Adam, RNN


class RNNTests(unittest.TestCase):
    def test_all_parameter_gradients(self):
        rows = check_gradients()
        self.assertEqual({row["parameter"] for row in rows}, {"Wxh", "Whh", "Why", "bh", "by"})
        self.assertTrue(all(row["relative_error"] < TOLERANCE for row in rows))

    def test_padding_does_not_change_loss_or_gradients(self):
        rng = np.random.default_rng(2)
        x = rng.normal(size=(2, 4, 3))
        modified = x.copy()
        modified[1, 2:] = 1000
        model = RNN(3, 4, 3, dtype=np.float64)
        lengths, labels = np.array([4, 2]), np.array([0, 2])
        loss, predictions, gradients = model.loss(x, lengths, labels, backward=True)
        other, other_predictions, other_gradients = model.loss(modified, lengths, labels, backward=True)
        self.assertEqual(loss, other)
        np.testing.assert_array_equal(predictions, other_predictions)
        for name, gradient in gradients.items():
            np.testing.assert_allclose(gradient, other_gradients[name])
        log_probs, (_, _, states) = model.forward(x, lengths)
        np.testing.assert_allclose(np.exp(log_probs).sum(axis=1), 1)
        np.testing.assert_array_equal(states[2, 1], states[4, 1])

    def test_padding_and_center_truncation(self):
        frames = np.arange(13 * 8, dtype=np.float32).reshape(8, 13)
        padded, length = pack(frames[:2], 4)
        self.assertEqual(length, 2)
        normalized = normalize(padded[None], np.array([length]), np.ones(13), np.ones(13))
        np.testing.assert_array_equal(normalized[0, :2], frames[:2] - 1)
        np.testing.assert_array_equal(normalized[0, 2:], 0)
        cropped, length = pack(frames, 4)
        self.assertEqual(length, 4)
        np.testing.assert_array_equal(cropped, frames[2:6])

    def test_adam_clips_and_reduces_loss(self):
        x = np.ones((2, 3, 3))
        model = RNN(3, 4, 3, dtype=np.float64)
        lengths, labels = np.array([3, 3]), np.array([1, 1])
        loss, _, gradients = model.loss(x, lengths, labels, backward=True)
        optimizer = Adam(model.params, clip=0.1)
        optimizer.update(gradients)
        first_norm = np.sqrt(sum(np.sum(moment ** 2) for moment in optimizer.first.values()))
        self.assertAlmostEqual(first_norm, 0.01)
        self.assertLess(model.loss(x, lengths, labels)[0], loss)
