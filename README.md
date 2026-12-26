# KarSein

Click-through rate prediction with shared embeddings, bit-wise and vector-wise interaction layers. See [the TOIS paper](https://doi.org/10.1145/3799425) and [the equations, input formats and migration notes](TOIS.md).

## MovieLens-1M

Install PyTorch, NumPy, pandas, scikit-learn and Matplotlib. Put `ratings.dat`, `users.dat` and `movies.dat` under `~/Data/ml-1m/`, then run

```bash
bash run_KarSein_ml-1m.sh
```

This example enables both branches, with multiplication in vector layers 0 and 1 only. It trains without pruning and evaluates the checkpoint with the lowest validation LogLoss. Train new weights for this model. Old checkpoints and measurements predate the model changes.

The optional `search0.sh` and `search1.sh` sweeps use validation data for model selection and write to separate files under `results/`. Evaluate a selected configuration with `main.py` without the `--validation_only` flag. The test split is used only for that final evaluation.

## Tests

```bash
python -m unittest discover -s tests -v
```

The tests run on CPU with synthetic inputs and do not require the MovieLens files.
