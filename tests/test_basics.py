import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent.parent))
from circles import circle_shares, project, strongest, waves
from data import P, split
from model import ClockNet
from train import train


class DataTests(unittest.TestCase):
    def test_no_question_is_in_both_sets(self):
        x_train, y_train, x_test, y_test = split(seed=0)
        train_set = {tuple(q) for q in x_train.tolist()}
        test_set = {tuple(q) for q in x_test.tolist()}
        self.assertFalse(train_set & test_set)
        self.assertEqual(len(train_set) + len(test_set), P * P)
        self.assertTrue(torch.equal(x_test.sum(1) % P, y_test))


class CircleTests(unittest.TestCase):
    def test_finds_a_circle_that_was_put_there(self):
        numbers = waves([7]) @ torch.randn(2, 64)
        self.assertEqual(strongest(numbers)[0], 7)
        self.assertAlmostEqual(circle_shares(numbers)[7], 1.0, places=4)

    def test_all_circles_together_give_back_the_embedding(self):
        numbers = torch.randn(P, 64)
        rebuilt = project(numbers, range(1, P // 2 + 1)) + numbers.mean(0)
        self.assertTrue(torch.allclose(rebuilt, numbers, atol=1e-4))


class TrainingTests(unittest.TestCase):
    def test_output_shape(self):
        self.assertEqual(ClockNet()(torch.tensor([[1, 2], [3, 4]])).shape, (2, P))

    def test_it_memorises_first(self):
        _, log = train(seed=0, weight_decay=1.0, max_steps=250, shuffle_answers=False)
        self.assertGreater(log[-1]["train_acc"], 0.99)
        self.assertLess(log[-1]["test_acc"], 0.5)


if __name__ == "__main__":
    unittest.main()
