# KarSein for CTR prediction

The model follows [Shi et al., ACM TOIS 44(4), Article 88 (2026)](https://doi.org/10.1145/3799425), Sections 4.3–4.6. Retrain the model when moving from the earlier implementation. The second vector layer can have a different input width, and the final readout no longer has a bias.

## Model and loss

- Both branches consume the same field embeddings of shape `[batch, m, D]`. The bit branch flattens them into `m * D` scalar inputs. The vector branch preserves the field axis.
- At vector layers 0 and 1, each of the previous layer’s `h` vectors is multiplied elementwise by every original embedding. The next layer gets the `h` previous vectors followed by all `h * m` products, including self-products in layer 0. Subsequent layers receive only the previous representation (Eq. 13).
- Each input row has one B-spline coefficient vector shared across coordinates and outputs. Separate matrices project the spline and SiLU activations, and the layer sums these projections (Eqs. 14–20).
- `model.forward_logits(inputs)` returns the sum of the bit score and the bias-free vector readout, shaped `[batch, 1]`. Calling `model(inputs)` applies one sigmoid to that sum (Eq. 21).
- Each KIL contributes L1 and entropy penalties for both projection matrices. For each matrix, entropy uses absolute weights normalized by their sum. The all-zero matrix contributes zero. The two penalty coefficients are independent (Section 4.6). Training never calls `prune`.

## Inputs

Pass `(dense, sparse, varsparse)` in the field order specified in `feature_dict`. Unused tensors can be `None`. Sparse IDs use embedding lookup. Sequence IDs have shape `[batch, fields, length]` and use a separate mean per field over all supplied positions. The numeric adapter is an implementation choice for continuous inputs. For each scalar field it learns a vector slope and offset, `e_i = x_i * v_i + b_i`. The bit branch receives these embeddings once.

```python
import torch
from models.KarSein import KARSEIN

fields = dict(dense_feature=["x1", "x2"], sparse_feature=[], varlen_sparse_feature=[])
model = KARSEIN(fields, {}, bit_width=[32, 32], vec_width=[6, 6],
                grid=5, k=2, emb_dim=16, pairwise_multiplication=[0, 1])
inputs = (torch.tensor([[0.2, -0.1], [-0.6, 0.8]]), None, None)
labels = torch.tensor([[0.], [1.]])
logits = model.forward_logits(inputs)
loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, labels)
loss += model.regularization_loss(regularize_activation=1e-3, regularize_entropy=1e-5)
```

## Running the example

With the MovieLens data prepared for the repository loader, run `bash run_KarSein_ml-1m.sh`. The example uses one candidate from the paper's hyperparameter ranges. Set `--reg_l1` and `--reg_entropy` separately, or pass `--reg` as a shared fallback. Model selection minimizes validation LogLoss. The script computes AUC and LogLoss over each full split and writes results to `results/all_tois.csv`.

Run `python -m unittest discover -s tests -v` from the repository root for CPU tests with synthetic inputs. The tests use PyTorch, NumPy, pandas and scikit-learn. Plotting also needs Matplotlib.

## Ablation

The historical module `models.KarSein_seperate` remains available for the independent-embedding ablation. Its bit and vector encoders have distinct parameters. It delegates both branches to the corrected implementation and uses one final sigmoid. Its state dictionary has changed as well. The training entry point uses the shared-embedding model.
