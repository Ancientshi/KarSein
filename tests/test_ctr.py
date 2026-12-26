"""Check the CTR example's metric aggregation and argument compatibility."""

import math
import unittest

import torch

from main import evaluate, parse_args


class Scores(torch.nn.Module):
    def forward_logits(self, inputs):
        return inputs[0]


class CTRTests(unittest.TestCase):
    def test_auc_includes_cross_batch_pairs(self):
        scores = torch.tensor([3., 2., 1., 0., -1.])
        labels = torch.tensor([1., 0., 1., 0., 0.])
        # Both two-item batches have perfect AUC. Pooled AUC is 5/6, and
        # the final single-item batch must count toward the LogLoss.
        for size in (2, 5):
            batches = [((s, None, None), y)
                       for s, y in zip(scores.split(size), labels.split(size))]
            loss, auc = evaluate(Scores(), batches, 'cpu')
            self.assertAlmostEqual(auc, 5/6)
            exact = sum(math.log1p(math.exp(s)) - s * y
                        for s, y in zip(scores.tolist(), labels.tolist()))
            self.assertAlmostEqual(loss, exact / len(labels), places=6)

    def test_regularization_arguments(self):
        args = parse_args(['--reg', '0.002'])
        self.assertEqual((args.reg_l1, args.reg_entropy), (.002, .002))
        args = parse_args(['--reg_l1', '.001', '--reg_entropy', '0'])
        self.assertEqual((args.reg_l1, args.reg_entropy), (.001, 0.))
        self.assertEqual(args.pairwise_multiplication, [0, 1])


if __name__ == '__main__':
    unittest.main()
