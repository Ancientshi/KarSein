import torch
import torch.nn as nn
from torch.nn.init import xavier_normal_, constant_
from models.Layer import KarSein_Layer

class KARSEIN(nn.Module):
    def __init__(self, feature_dict,vocab_size_dict, bit_width, vec_width, grid=3, k=3, noise_scale=0.1, noise_scale_base=0.1, base_fun=torch.nn.SiLU, grid_eps=1.0, grid_range=[-1,1],scale_spline=1.0,use_bit_wise=True,use_vec_wise=True,emb_dim=16,pairwise_multiplication=[0,1]):
        super(KARSEIN, self).__init__()
        self.bit_width=bit_width
        self.vec_width=vec_width
        self.grid=grid
        self.k=k
        self.noise_scale=noise_scale
        self.noise_scale_base=noise_scale_base
        self.base_fun=base_fun
        self.grid_eps=grid_eps
        self.grid_range=grid_range
        self.scale_spline=scale_spline
        self.emb_dim=emb_dim
        if not (use_bit_wise or use_vec_wise):
            raise ValueError("Enable at least one KarSein branch.")
        self.pairwise_multiplication = tuple(pairwise_multiplication)
        if any(i not in (0, 1) for i in self.pairwise_multiplication):
            raise ValueError("Catalysis is limited to the first two vector layers (0, 1).")
        self.use_bit_wise=use_bit_wise
        self.use_vec_wise=use_vec_wise
        
        self.dense_feature=feature_dict['dense_feature']
        self.sparse_feature=feature_dict['sparse_feature']
        self.varlen_sparse_feature=feature_dict['varlen_sparse_feature']
        self.vocab_size_dict=vocab_size_dict
        
        
        self.sparse2emb_embeddings = nn.ModuleDict({
            name: nn.Embedding(num_embeddings=self.vocab_size_dict[name], embedding_dim=self.emb_dim)
            for name in self.sparse_feature
        })
        
        self.varsparse2emb_embeddings = nn.ModuleDict({
            name: nn.Embedding(num_embeddings=self.vocab_size_dict[name], embedding_dim=self.emb_dim)
            for name in self.varlen_sparse_feature
        })
        
        self.emb_num = len(self.sparse_feature) + len(self.varlen_sparse_feature) + len(self.dense_feature)
        if not self.emb_num:
            raise ValueError("At least one input field is required.")
        if self.dense_feature:
            # A learned affine embedding for each numeric field, shared by both branches.
            self.dense_weight = nn.Parameter(torch.empty(len(self.dense_feature), self.emb_dim))
            nn.init.uniform_(self.dense_weight, -1., 1.)
            self.dense_bias = nn.Parameter(torch.zeros_like(self.dense_weight))
        self.concatenated_emb_dim=self.emb_dim*self.emb_num
        
        if self.use_bit_wise:
            width_karsein_bit=self.concatenated_emb_dim
            self.karsein_bit_width=[width_karsein_bit]+self.bit_width+[1]
            self.karsein_bit=KarSein_Layer(self.karsein_bit_width,grid_size=grid,spline_order=k,scale_noise=noise_scale,scale_base=noise_scale_base,scale_spline=scale_spline,base_activation=base_fun,grid_eps=grid_eps,grid_range=grid_range)
        
        if self.use_vec_wise:
            self.karsein_vec_width=[self.emb_num]+self.vec_width+[1]
            self.karsein_vec_list=nn.ModuleList()
            
            output_dim=self.emb_num
            for i in range(len(self.karsein_vec_width)-1):
                if i in self.pairwise_multiplication:
                    input_dim = output_dim * (1 + self.emb_num)
                else:
                    input_dim=output_dim
                    
                output_dim=self.karsein_vec_width[i+1]
                kan=KarSein_Layer([input_dim,output_dim],grid_size=grid,spline_order=k,scale_noise=noise_scale,scale_base=noise_scale_base,scale_spline=scale_spline,base_activation=base_fun,grid_eps=grid_eps,grid_range=grid_range,emb_dim=self.emb_dim)
                self.karsein_vec_list.append(kan)
            
            self.vec_pred_layer=nn.Linear(self.karsein_vec_width[-1]*self.emb_dim, 1, bias=False)
        
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Embedding):
            xavier_normal_(module.weight.data)
        elif isinstance(module, nn.Linear):
            xavier_normal_(module.weight.data)
            if module.bias is not None:
                constant_(module.bias.data, 0)
            
            
    def cross_feature(self, x1, x2):
        """All ordered field pairs, including self-products when x1 == x2."""
        return (x1.unsqueeze(2) * x2.unsqueeze(1)).flatten(1, 2)

    def forward_(self, x):
        dense, sparse, varsparse = x
        fields = [
            embedding(sparse[:, index].long())
            for index, embedding in enumerate(self.sparse2emb_embeddings.values())
        ]
        for index, embedding in enumerate(self.varsparse2emb_embeddings.values()):
            # Pool the sequence axis independently for each field.
            fields.append(embedding(varsparse[:, index].long()).mean(dim=1))
        parts = [torch.stack(fields, dim=1)] if fields else []
        if self.dense_feature:
            parts.append(dense.unsqueeze(-1) * self.dense_weight + self.dense_bias)
        shared = parts[0] if len(parts) == 1 else torch.cat(parts, dim=1)
        return dense, shared.flatten(1), shared

    def _vector_output(self, shared, inspect=None):
        previous = shared
        for i, layer in enumerate(self.karsein_vec_list):
            features = previous
            if i in self.pairwise_multiplication:
                products = self.cross_feature(previous, shared)
                features = torch.cat((previous, products), dim=1)
            layer_input = features.transpose(1, 2)
            if inspect is not None:
                inspect(i, layer, layer_input)
            previous = layer(layer_input).transpose(1, 2)
        return previous.flatten(1)

    def forward_logits(self, x):
        """Return unnormalized scores of shape [batch, 1] for BCEWithLogitsLoss."""
        _, flat, shared = self.forward_(x)
        logits = self.karsein_bit(flat) if self.use_bit_wise else 0
        if self.use_vec_wise:
            logits = logits + self.vec_pred_layer(self._vector_output(shared))
        return logits

    def forward(self, x):
        return torch.sigmoid(self.forward_logits(x))

    def regularization_loss(self, regularize_activation=1.0, regularize_entropy=1.0):
        layer_list=[]
        if self.use_bit_wise:
            layer_list.append(self.karsein_bit)
        if self.use_vec_wise:
            layer_list.extend(self.karsein_vec_list)
        
        return sum(
            layer.regularization_loss(regularize_activation, regularize_entropy)
            for layer in layer_list
        )

    @torch.no_grad()
    def plot(self, folder='./img', x=None):
        _, flat, shared = self.forward_(x)
        if self.use_bit_wise:
            self.karsein_bit.plot(f'{folder}_bit', 'karsein_bit_network', flat)
        if self.use_vec_wise:
            def draw(i, layer, inputs):
                layer.plot(f'{folder}_vec_{i}', f'karsein_vec_network_{i}', inputs)
            self._vector_output(shared, draw)

    @torch.no_grad()
    def prune(self, x, threshold):
        _, flat, shared = self.forward_(x)
        if self.use_bit_wise:
            self.karsein_bit.prune(flat, threshold)
        if self.use_vec_wise:
            self._vector_output(shared, lambda i, layer, inputs: layer.prune(inputs, threshold))
