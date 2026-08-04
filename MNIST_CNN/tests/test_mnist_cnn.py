import sys
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from MNIST_CNN.src.model import SimpleCNN


class TestSimpleCNN(unittest.TestCase):
    def test_output_shape(self) -> None:
        model  = SimpleCNN(num_classes=10)
        images = torch.randn(2, 1, 28, 28)

        with torch.no_grad():
            outputs = model(images)

        self.assertEqual(tuple(outputs.shape), (2, 10))


if __name__ == "__main__":
    unittest.main()
