import unittest

import torch
from torch import nn

from program3 import MODELS, build_model, encode, seed_all, vocabulary


class Program3Tests(unittest.TestCase):
    config = dict(vocab_size=12, embedding_dim=4, channels=3, dropout=0.3)

    def test_tokenization_vocabulary_and_padding(self):
        vocab = vocabulary(["Ball, ball!", "Fed"], limit=5)
        self.assertEqual(vocab, {"ball": 2, "!": 3, ",": 4})
        self.assertEqual(encode("BALL, fed!", vocab, 6), [2, 4, 1, 3, 0, 0])
        self.assertEqual(encode("BALL, fed!", vocab, 2), [2, 4])

    def test_logits_and_all_padding(self):
        for name in MODELS:
            with self.subTest(model=name), torch.no_grad():
                model = build_model(name, self.config).eval()
                short = torch.tensor([[2, 3, 4, 5, 6], [0, 0, 0, 0, 0]])
                padded = nn.functional.pad(short, (0, 5))
                logits = model(padded)
                self.assertEqual(logits.shape, (2, 4))
                torch.testing.assert_close(logits[1], model.classifier.bias)
                if name == "baseline":
                    torch.testing.assert_close(model(short), logits)

    def test_gate_initialization_and_effect(self):
        seed_all(42)
        standard = build_model("cnn", self.config).eval()
        seed_all(42)
        gated = build_model("gated_cnn", self.config).eval()
        for name, value in standard.state_dict().items():
            torch.testing.assert_close(gated.state_dict()[name], value)
        for layer in gated.gates:
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)
        ids = torch.tensor([[2, 3, 4, 5, 6]])
        with torch.no_grad():
            bias = standard.classifier.bias
            torch.testing.assert_close(gated(ids) - bias, (standard(ids) - bias) * 0.5)


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
