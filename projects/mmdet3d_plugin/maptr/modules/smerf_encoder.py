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

        self.mlp = nn.Sequential(
            nn.Linear(self.num_points * self.embed_dim, self.d_model * 2),
            nn.ReLU(),
            nn.Linear(self.d_model * 2, self.d_model),
            nn.LayerNorm(self.d_model)
        )

    def _sinusoidal_positional_encoding(self, coords):
        # 坐标规范化
        coords_norm = (coords + 30.0) / 60.0 * 2 * math.pi 
        
        batch, M, N, _ = coords.shape
        # 生成 64 个频率因子
        dim_t = torch.arange(self.embed_dim // 4, dtype=torch.float32, device=coords.device)
        dim_t = self.temperature ** (2 * (dim_t // 2) / (self.embed_dim // 2))

        pos_x = coords_norm[..., 0, None] / dim_t
        pos_y = coords_norm[..., 1, None] / dim_t

        # 【修复】：对 64 个频率全部做 sin 和 cos，stack 后变成 (..., 64, 2)
        # 展平后变成 128 维
        pos_x = torch.stack((pos_x.sin(), pos_x.cos()), dim=-1).flatten(-2)
        pos_y = torch.stack((pos_y.sin(), pos_y.cos()), dim=-1).flatten(-2)

        # y的128维 + x的128维 = 256维 (等于 embed_dim)
        pos_embed = torch.cat((pos_y, pos_x), dim=-1) # (B, M, N, embed_dim)
        return pos_embed

    
    def forward(self, sd_map_vectors):
        # 1. 正弦位置编码
        encoded_points = self._sinusoidal_positional_encoding(sd_map_vectors)
        # 2. 展平 (B, M, 11 * 256) -> 即 (B, M, 2816)
        encoded_lines = encoded_points.view(encoded_points.size(0), encoded_points.size(1), -1) 
        # 3. MLP 输出 Prior Tokens
        prior_tokens = self.mlp(encoded_lines) # (B, M, d_model)
        return prior_tokens