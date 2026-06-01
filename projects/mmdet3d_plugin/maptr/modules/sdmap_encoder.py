import torch
import torch.nn as nn
import math

class SMERFEncoder(nn.Module):
    def __init__(self, embed_dim=256, d_model=256, num_points=11):
        """
        依据 SMERF 论文复现的 SD Map Encoder
        :param embed_dim: 将(x,y)通过SinCos编码后提升到的维度 (论文中推荐 d=32 或更高)
        :param d_model: 输出的 Prior Tokens 的最终维度 (需与 MapTR Decoder 维度对齐，通常为 256)
        :param num_points: 每条线的点数 (默认11)
        """
        super().__init__()
        self.embed_dim = embed_dim
        self.num_points = num_points
        self.d_model = d_model
        self.temperature = 10000

        # 一个简单的 MLP，将正弦编码后的高维点集特征融合成一条线的 Token
        # 输入维度: num_points * embed_dim，输出维度: d_model
        self.mlp = nn.Sequential(
            nn.Linear(self.num_points * self.embed_dim, self.d_model * 2),
            nn.ReLU(),
            nn.Linear(self.d_model * 2, self.d_model),
            nn.LayerNorm(self.d_model)
        )

    def _sinusoidal_positional_encoding(self, coords):
        """
        SMERF 的核心：对连续坐标 (x, y) 进行正弦位置编码
        :param coords: shape (Batch, M, N, 2), 取值为规范化后的坐标
        :return: shape (Batch, M, N, embed_dim)
        """
        # 将坐标规范化到 0 ~ 2*pi (假设感知范围大概是 -30 到 30)
        # 加上 30 是为了把负坐标移到正数，60是总范围
        coords_norm = (coords + 30.0) / 60.0 * 2 * math.pi 
        
        batch, M, N, _ = coords.shape
        # embed_dim 必须是偶数，且因为我们有 x 和 y，我们将 embed_dim 分为四份
        dim_t = torch.arange(self.embed_dim // 4, dtype=torch.float32, device=coords.device)
        dim_t = self.temperature ** (2 * (dim_t // 2) / (self.embed_dim // 2))

        pos_x = coords_norm[..., 0, None] / dim_t
        pos_y = coords_norm[..., 1, None] / dim_t

        pos_x = torch.stack((pos_x[..., 0::2].sin(), pos_x[..., 1::2].cos()), dim=-1).flatten(-2)
        pos_y = torch.stack((pos_y[..., 0::2].sin(), pos_y[..., 1::2].cos()), dim=-1).flatten(-2)

        # 拼接 x 和 y 的高频特征
        pos_embed = torch.cat((pos_y, pos_x), dim=-1) # (Batch, M, N, embed_dim)
        return pos_embed

    def forward(self, sd_map_vectors):
        """
        :param sd_map_vectors: (Batch, M, num_points, 2)
        :return prior_tokens: (Batch, M, d_model)  -> 准备喂给 Cross-Attention 的 K和V
        """
        # 1. 正弦位置编码
        encoded_points = self._sinusoidal_positional_encoding(sd_map_vectors) # (B, M, N, embed_dim)
        
        # 2. 将一条线上的 N 个点展平，交由 MLP 处理
        # (B, M, N * embed_dim)
        encoded_lines = encoded_points.view(encoded_points.size(0), encoded_points.size(1), -1) 
        
        # 3. 通过 MLP 得到最终的 Prior Tokens
        prior_tokens = self.mlp(encoded_lines) # (B, M, d_model)
        
        return prior_tokens