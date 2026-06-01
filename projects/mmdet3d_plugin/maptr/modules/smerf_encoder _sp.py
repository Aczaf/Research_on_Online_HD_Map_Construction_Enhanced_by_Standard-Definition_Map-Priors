import torch
import torch.nn as nn
import math

class SMERFEncoder(nn.Module):
    def __init__(self, embed_dim=256, d_model=256, num_points=20):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_points = num_points
        self.d_model = d_model
        self.temperature = 10000

        # ================== 【核心修改】 ==================
        # Ablation 版：因为不经过正弦编码，输入只剩下 x 和 y
        # 所以 MLP 的输入维度从 (num_points * embed_dim) 变成了 (num_points * 2)
        # 例如 20 个点 * 2 = 40 维
        self.mlp = nn.Sequential(
            nn.Linear(self.num_points * 2, self.d_model * 2),
            nn.ReLU(),
            nn.Linear(self.d_model * 2, self.d_model),
            nn.LayerNorm(self.d_model)
        )
        # ==================================================

    def _sinusoidal_positional_encoding(self, coords):
        # 这个函数保留在这里没关系，只要下面 forward 不调用它就不会起作用
        coords_norm = (coords + 30.0) / 60.0 * 2 * math.pi 
        
        batch, M, N, _ = coords.shape
        dim_t = torch.arange(self.embed_dim // 4, dtype=torch.float32, device=coords.device)
        dim_t = self.temperature ** (2 * (dim_t // 2) / (self.embed_dim // 2))

        pos_x = coords_norm[..., 0, None] / dim_t
        pos_y = coords_norm[..., 1, None] / dim_t

        pos_x = torch.stack((pos_x.sin(), pos_x.cos()), dim=-1).flatten(-2)
        pos_y = torch.stack((pos_y.sin(), pos_y.cos()), dim=-1).flatten(-2)

        pos_embed = torch.cat((pos_y, pos_x), dim=-1) 
        return pos_embed

    def forward(self, sd_map_vectors):
        # sd_map_vectors 形状: (B, M, num_points, 2)
        
        # 1. 越过正弦位置编码，直接把 2 维的 (x,y) 展平为 (B, M, num_points * 2)
        flat_coords = sd_map_vectors.view(sd_map_vectors.size(0), sd_map_vectors.size(1), -1)
        
        # 2. 直接使用 __init__ 中定义好的 self.mlp
        prior_tokens = self.mlp(flat_coords) # (B, M, d_model)
        
        return prior_tokens