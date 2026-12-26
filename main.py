import argparse
import copy
import os
import random
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
import torch
import torch.nn as nn
import torch.optim as optim

from models.KarSein import KARSEIN


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Configure the model settings.")
    parser.add_argument('--seed', type=int, default=42, help='Random Seed')
    parser.add_argument('--netname', type=str, default='KARSEIN', help='Network Name')
    parser.add_argument('--use_bit_wise', type=int, default=1, help='Use KarSein_bit')
    parser.add_argument('--use_vec_wise', type=int, default=1, help='Use KarSein_vec')
    parser.add_argument('--pairwise_multiplication', type=int, nargs='+', choices=[0, 1], default=[0, 1],
                        help='Zero-based vector layers with pairwise multiplication')
    parser.add_argument('--emb_dim', type=int, default=16, help='Embedding Dimension')
    parser.add_argument('--bit_width', type=int, nargs='+', default=[32, 32], help='Network Width Configuration for KarSein_bit')
    parser.add_argument('--vec_width', type=int, nargs='+', default=[6, 6], help='Network Width Configuration for KarSein_vec')
    parser.add_argument('--grid', type=int, default=5, help='B-Spline Grid Size')
    parser.add_argument('--k', type=int, default=2, help='B-Spline Order')
    parser.add_argument('--dataset', type=str, default='ml-1m', help='Dataset')
    parser.add_argument('--task', type=str, default='CTR', choices=['CTR'], help='Task Type (CTR)')
    parser.add_argument('--epochs', type=int, default=5, help='Number of Epochs')
    parser.add_argument('--batch_size', type=int, default=512, help='Batch Size for Training, 10*batch_size for Evaluation')
    parser.add_argument('--reg', type=float, help='Legacy shared L1 and entropy coefficient')
    parser.add_argument('--reg_l1', type=float, help='L1 coefficient (default 1e-3)')
    parser.add_argument('--reg_entropy', type=float, help='Entropy coefficient (default 1e-5)')
    parser.add_argument('--lr', type=float, default=0.001, help='Learning Rate')
    parser.add_argument('--weight_decay', type=float, default=1e-5, help='Weight Decay Rate')
    parser.add_argument('--gamma', type=float, default=0.9, help='Gamma Value for Optimizer')
    parser.add_argument('--note', type=str, default='None', help='Extra Notes for The Experiment')
    parser.add_argument('--device_index', type=int, default=0, help='Device Index')
    parser.add_argument('--validation_only', action='store_true',
                        help='Record validation scores without evaluating the test split')
    args = parser.parse_args(argv)
    if args.reg_l1 is None:
        args.reg_l1 = args.reg if args.reg is not None else 1e-3
    if args.reg_entropy is None:
        args.reg_entropy = args.reg if args.reg is not None else 1e-5
    if args.reg_l1 < 0 or args.reg_entropy < 0:
        parser.error('Regularization coefficients must be non-negative.')
    return args


def count_parameters(model):
    noemb_params = 0
    emb_params = 0

    for name, param in model.named_parameters():
        if param.requires_grad:
            if 'emb' in name or name in ('dense_weight', 'dense_bias'):
                emb_params += param.numel()
            else:
                noemb_params += param.numel()

    return emb_params, noemb_params


model_classes = {
    'KARSEIN': KARSEIN
}


def initialize_model_KARSEIN(netname, feature_dict,vocab_size_dict):
    if netname in model_classes:
        model = model_classes[netname](
            feature_dict, vocab_size_dict, args.bit_width, args.vec_width, args.grid, args.k,
            use_bit_wise=args.use_bit_wise, use_vec_wise=args.use_vec_wise,
            emb_dim=args.emb_dim, pairwise_multiplication=args.pairwise_multiplication,
        )
        return model
    else:
        sys.exit(f"No model found with the name {netname}")

def init_model(feature_dict,vocab_size_dict):
    if 'KARSEIN' in args.netname:
        model = initialize_model_KARSEIN(args.netname,feature_dict,vocab_size_dict)
    else:
        sys.exit(f'No model found with the name {args.netname}')

    model = model.to(device)

    emb_param_count, no_emb_param_count = count_parameters(model)
    emb_param_count_millions = emb_param_count / 1e6
    no_emb_param_count_millions = no_emb_param_count / 1e6
    print(f"Embedding parameters: {emb_param_count_millions:.6f} million")
    print(f"No embedding parameters: {no_emb_param_count_millions:.6f} million")
    return model


criterion = nn.BCEWithLogitsLoss()


@torch.no_grad()
def evaluate(model, loader, device):
    """Pool all observations so batch boundaries cannot change AUC or LogLoss."""
    model.eval()
    scores, targets = [], []
    for inputs, labels in loader:
        inputs = [value.to(device) if value is not None else None for value in inputs]
        scores.append(model.forward_logits(inputs).flatten().cpu())
        targets.append(labels.flatten().float().cpu())
    scores = torch.cat(scores)
    targets = torch.cat(targets)
    loss = criterion(scores, targets).item()
    auc = roc_auc_score(targets.numpy(), scores.numpy()) if targets.unique().numel() > 1 else float('nan')
    return loss, auc


def train(model=None):
    best_model = None
    best_loss = float('inf')
    if model is None:
        model = init_model(feature_dict, vocab_size_dict)

    optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = optim.lr_scheduler.ExponentialLR(optimizer, gamma=args.gamma)

    for epoch in range(args.epochs):
        model.train()
        train_loss = 0.
        count = 0
        for inputs, labels in train_loader:
            inputs = [value.to(device) if value is not None else None for value in inputs]
            labels = labels.to(device).float().flatten()
            optimizer.zero_grad()
            logits = model.forward_logits(inputs).flatten()
            loss = criterion(logits, labels) + model.regularization_loss(
                regularize_activation=args.reg_l1, regularize_entropy=args.reg_entropy
            )
            train_loss += loss.item() * labels.numel()
            count += labels.numel()
            loss.backward()
            optimizer.step()
        scheduler.step()
        print(f"Epoch: {epoch}, Train Loss: {train_loss / count:.4f}")

        val_loss, val_auc = evaluate(model, val_loader, device)
        print(f"Epoch: {epoch}, Val Loss: {val_loss:.4f}, Val AUC: {val_auc:.4f}")
        if val_loss < best_loss:
            best_loss = val_loss
            best_model = copy.deepcopy(model)

    if best_model is None:
        raise RuntimeError('No checkpoint with finite validation loss was obtained.')
    return best_model


if __name__ == '__main__':
    args = parse_args()
    from utils import get_loader

    device = torch.device(f'cuda:{args.device_index}' if torch.cuda.is_available() else 'cpu')
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    torch.backends.cudnn.deterministic = True
    train_loader, val_loader, test_loader, feature_dict, vocab_size_dict = get_loader(
        name=args.dataset, batch_size=args.batch_size, seed=args.seed
    )
    print(f'Train Size: {len(train_loader.dataset)}, Val Size: {len(val_loader.dataset)}, '
          f'CTR Test Size: {len(test_loader.dataset)}')

    best_model = train()
    os.makedirs('results', exist_ok=True)
    if args.validation_only:
        val_loss, val_auc = evaluate(best_model, val_loader, device)
        row = dict(vars(args), val_auc=val_auc, val_logloss=val_loss)
        csv_file_path = f'results/validation_{args.device_index}.csv'
    else:
        test_loss, test_auc = evaluate(best_model, test_loader, device)
        print(f"Best Model, AUC: {test_auc:.4f}, LogLoss: {test_loss:.4f}")
        row = dict(vars(args), test_auc=test_auc, test_logloss=test_loss)
        csv_file_path = 'results/all_tois.csv'
    pd.DataFrame([row]).to_csv(csv_file_path, mode='a', header=not os.path.exists(csv_file_path), index=False)
