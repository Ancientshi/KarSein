"""Independent-embedding ablation. The TOIS model is models.KarSein.KARSEIN.

Retain the historical module spelling and constructor. Both single-branch
models implement the same KILs as the main network, with independent encoders.
"""
import torch
from torch import nn
from models.KarSein import KARSEIN as SharedKarSein


class KARSEIN(nn.Module):
    def __init__(self, feature_dict, vocab_size_dict, bit_width, vec_width,
                 grid=3, k=3, noise_scale=0.1, noise_scale_base=0.1,
                 base_fun=nn.SiLU, grid_eps=1.0, grid_range=(-1, 1),
                 scale_spline=1.0, use_bit_wise=True, use_vec_wise=True,
                 emb_dim=16, pairwise_multiplication=(0, 1)):
        super().__init__()
        if not (use_bit_wise or use_vec_wise):
            raise ValueError("Enable at least one KarSein branch.")
        self.use_bit_wise = use_bit_wise
        self.use_vec_wise = use_vec_wise
        args = (feature_dict, vocab_size_dict, bit_width, vec_width, grid, k,
                noise_scale, noise_scale_base, base_fun, grid_eps, grid_range, scale_spline)
        options = dict(emb_dim=emb_dim, pairwise_multiplication=pairwise_multiplication)
        self.branches = nn.ModuleDict()
        if use_bit_wise:
            self.branches['bit'] = SharedKarSein(*args, use_bit_wise=True,
                                                 use_vec_wise=False, **options)
        if use_vec_wise:
            self.branches['vec'] = SharedKarSein(*args, use_bit_wise=False,
                                                 use_vec_wise=True, **options)

    def forward_bit(self, x):
        return self.branches['bit'].forward_(x)

    def forward_vec(self, x):
        return self.branches['vec'].forward_(x)

    def forward_logits(self, x):
        return sum(branch.forward_logits(x) for branch in self.branches.values())

    def forward(self, x):
        return torch.sigmoid(self.forward_logits(x))

    def regularization_loss(self, regularize_activation=1.0, regularize_entropy=1.0):
        return sum(branch.regularization_loss(regularize_activation, regularize_entropy)
                   for branch in self.branches.values())

    def plot(self, folder='./img', x=None):
        for branch in self.branches.values():
            branch.plot(folder, x)

    def prune(self, x, threshold):
        for branch in self.branches.values():
            branch.prune(x, threshold)
