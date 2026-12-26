"""CPU regression tests for KarSein. No external datasets or GPU required."""

import math
import unittest
from unittest.mock import patch

import torch
from torch.nn.functional import binary_cross_entropy_with_logits

from models.KarSein import KARSEIN
from models.Layer import KANLinear, KANLinear2D, KarSein_Layer


def numeric_model(n=2, **kwargs):
    fields = dict(dense_feature=[f"x{i}" for i in range(n)], sparse_feature=[],
                  varlen_sparse_feature=[])
    return KARSEIN(fields, {}, [4, 3], [3, 2], emb_dim=2, grid=5, k=2, **kwargs)


def kil_reference(layer, inputs):
    """Equations (14)–(20) on [batch, fields, coordinates], row by row."""
    outputs = []
    for i, knots in enumerate(layer.grid):
        x = inputs[:, i]
        basis = [((x >= a) & (x < b)).to(x.dtype)
                 for a, b in zip(knots, knots[1:])]
        for k in range(1, layer.spline_order + 1):
            basis = [
                (x - knots[j]) / (knots[j+k] - knots[j]) * basis[j]
                + (knots[j+k+1] - x) / (knots[j+k+1] - knots[j+1]) * basis[j+1]
                for j in range(len(basis) - 1)
            ]
        outputs.append(sum(w * b for w, b in zip(layer.B_spline_weight[i], basis)))
    spline = torch.stack(outputs, dim=1)
    return (layer.spline_weight @ spline
            + layer.base_weight @ (inputs * torch.sigmoid(inputs)))


class KarSeinTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(14)

    @torch.no_grad()
    def test_equations_and_single_sigmoid(self):
        model = numeric_model().double()
        data = torch.tensor([[-0.8, 0.43], [0.54, -0.7]], dtype=torch.float64)
        x = (data, None, None)
        model.dense_bias.fill_(0.07)
        shared = data[:, :, None] * model.dense_weight + model.dense_bias
        bit = shared.reshape(2, 4, 1)
        for layer in model.karsein_bit.layers:
            bit = kil_reference(layer, bit)
        vec = shared
        for i, block in enumerate(model.karsein_vec_list):
            if i < 2:
                products = [h * e for h in vec.unbind(1) for e in shared.unbind(1)]
                vec = torch.cat((vec, torch.stack(products, dim=1)), dim=1)
            layer = block.layers[0]
            self.assertEqual(layer.in_features, (6, 9, 2)[i])
            vec = kil_reference(layer, vec)
        self.assertIsNone(model.vec_pred_layer.bias)
        expected = bit.squeeze(-1) + (vec[:, 0] @ model.vec_pred_layer.weight.T)
        torch.testing.assert_close(model.forward_logits(x), expected)
        torch.testing.assert_close(model(x), expected.sigmoid())

    def test_separate_encoder_ablation(self):
        from models.KarSein_seperate import KARSEIN as Separate
        fields = dict(dense_feature=["d"], sparse_feature=[], varlen_sparse_feature=[])
        net = Separate(fields, {}, [4], [3, 2], grid=5, k=2, emb_dim=3)
        x = (torch.ones(2, 1), None, None)
        bit, vec = net.branches.values()
        self.assertIsNot(bit.dense_weight, vec.dense_weight)
        expected = (bit.forward_logits(x) + vec.forward_logits(x)).sigmoid()
        torch.testing.assert_close(net(x), expected)

    def test_both_branches_share_dense_fields(self):
        for n in (18, 24):
            model = numeric_model(n)
            data = (torch.rand(3, n) * 2 - 1, None, None)
            logits = model.forward_logits(data)
            self.assertEqual(tuple(logits.shape), (3, 1))
            target = torch.tensor([[1.], [0.], [1.]])
            binary_cross_entropy_with_logits(logits, target).backward()
            for name, param in model.named_parameters():
                self.assertIsNotNone(param.grad, name)
                self.assertTrue(torch.isfinite(param.grad).all(), name)
            self.assertFalse(any(hasattr(m, "block_index") for m in model.modules()))

    def test_sparse_and_sequence_fields(self):
        for dense_count in (0, 1):
            fields = dict(dense_feature=["d"] * dense_count,
                          sparse_feature=["user", "item"], varlen_sparse_feature=["a", "b"])
            model = KARSEIN(fields, dict(user=5, item=5, a=5, b=5), [4], [3, 2], emb_dim=3)
            dense = torch.ones(2, dense_count)
            ids = torch.tensor([[1, 2], [3, 4]])
            seq = torch.tensor([[[0, 1], [1, 2]], [[2, 3], [3, 4]]])
            x = (dense, ids, seq)
            _, flat, shared = model.forward_(x)
            self.assertEqual(tuple(shared.shape), (2, 4 + dense_count, 3))
            torch.testing.assert_close(flat, shared.flatten(1))
            for i, name in enumerate(("a", "b")):
                expected = model.varsparse2emb_embeddings[name](seq[:, i]).mean(1)
                torch.testing.assert_close(shared[:, 2+i], expected)
            self.assertEqual(tuple(model(x).shape), (2, 1))

    def test_independent_penalties_and_zero_weights(self):
        for cls in (KANLinear, KANLinear2D):
            layer = cls(2, 2).double()
            with torch.no_grad():
                layer.base_weight.copy_(torch.tensor([[1., -1.], [0., 0.]]))
                layer.spline_weight.fill_(-2.)
            self.assertAlmostEqual(layer.regularization_loss(1., 0.).item(), 10.)
            self.assertAlmostEqual(layer.regularization_loss(0., 1.).item(), math.log(8.))
            self.assertAlmostEqual(layer.regularization_loss(.3, .4).item(),
                                   3. + .4 * math.log(8.))
            with torch.no_grad():
                layer.base_weight.zero_()
                layer.spline_weight.zero_()
            loss = layer.regularization_loss()
            self.assertEqual(loss.item(), 0.)
            loss.backward()
            for w in (layer.base_weight, layer.spline_weight):
                self.assertTrue(torch.isfinite(w.grad).all())

    def test_plot_and_prune_use_inference_shapes(self):
        model = numeric_model()
        data = (torch.randn(5, 2), None, None)
        expected = [(5, 4), (5, 2, 6), (5, 2, 9), (5, 2, 2)]
        for method in ("plot", "prune"):
            with patch.object(KarSein_Layer, method, autospec=True) as capture:
                if method == "plot":
                    model.plot(x=data)
                    position = -1
                else:
                    model.prune(data, 0.)
                    position = -2
                actual = [tuple(c.args[position].shape) for c in capture.call_args_list]
                self.assertEqual(actual, expected)

    def test_branch_options(self):
        data = (torch.ones(1, 2), None, None)
        for bit, vec in ((True, False), (False, True)):
            model = numeric_model(use_bit_wise=bit, use_vec_wise=vec)
            torch.testing.assert_close(model(data), model.forward_logits(data).sigmoid())
        with self.assertRaises(ValueError):
            numeric_model(use_bit_wise=False, use_vec_wise=False)
        with self.assertRaises(ValueError):
            numeric_model(pairwise_multiplication=[0, 1, 2])


if __name__ == "__main__":
    unittest.main()
