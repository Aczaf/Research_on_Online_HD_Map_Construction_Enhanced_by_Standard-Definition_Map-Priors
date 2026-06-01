import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.colors import Normalize
import torch
import os


def visualize_cross_attention_weights(
    attn_weights,           # (num_heads, num_query, M) 或 (num_query, M)
    num_query,              # query 数量
    num_prior,              # SD map token 数量 (M)
    save_path,
    layer_idx=0,
    sample_idx=0,
):
    """
    可视化 Cross-Attention 权重矩阵
    
    Args:
        attn_weights: 注意力权重，shape (num_heads, num_query, M) 或 (num_query, M)
        num_query: query 数量
        num_prior: SD map token 数量
        save_path: 保存路径
        layer_idx: decoder 层索引
        sample_idx: batch 中的样本索引
    """
    if attn_weights.dim() == 3:
        num_heads = attn_weights.shape[0]
        fig, axes = plt.subplots(2, 4, figsize=(16, 8))
        axes = axes.flatten()
        
        for h in range(min(num_heads, 8)):
            im = axes[h].imshow(
                attn_weights[h].cpu().numpy(),
                aspect='auto',
                cmap='viridis',
                norm=Normalize(vmin=1/num_prior, vmax=attn_weights[h].max().item())
            )
            axes[h].set_title(f'Head {h}')
            axes[h].set_xlabel('SD Map Token Index')
            axes[h].set_ylabel('Query Index')
            plt.colorbar(im, ax=axes[h], fraction=0.046)
        
        for h in range(num_heads, 8):
            axes[h].axis('off')
        
        plt.suptitle(f'Cross-Attention Weights (Layer {layer_idx}, Sample {sample_idx})')
        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
    
    elif attn_weights.dim() == 2:
        # 单头或平均后的权重
        fig, ax = plt.subplots(1, 1, figsize=(10, 8))
        im = ax.imshow(
            attn_weights.cpu().numpy(),
            aspect='auto',
            cmap='viridis',
            norm=Normalize(vmin=1/num_prior, vmax=attn_weights.max().item())
        )
        ax.set_title(f'Cross-Attention Weights (avg over heads, Layer {layer_idx})')
        ax.set_xlabel('SD Map Token Index')
        ax.set_ylabel('Query Index')
        plt.colorbar(im, ax=ax, fraction=0.046)
        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()


def visualize_entropy_distribution(
    attn_weights,           # (num_query, M) 平均后的权重
    save_path,
    layer_idx=0,
    sample_idx=0,
):
    """
    可视化每个 query 对 SD map tokens 的注意力熵分布
    熵越高说明注意力越均匀（对 SD map 无偏好）
    熵越低说明注意力集中在少数 tokens 上
    """
    # 计算每个 query 的熵
    # H(q) = -sum(p * log(p))
    epsilon = 1e-8
    entropy = -(attn_weights * torch.log(attn_weights + epsilon)).sum(dim=-1)  # (num_query,)
    max_entropy = np.log(attn_weights.shape[-1])  # 均匀分布时的最大熵
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # 子图1：熵直方图
    axes[0].hist(entropy.cpu().numpy(), bins=30, color='steelblue', edgecolor='white', alpha=0.8)
    axes[0].axvline(x=max_entropy, color='red', linestyle='--', label=f'Max entropy = {max_entropy:.2f}')
    axes[0].set_xlabel('Entropy')
    axes[0].set_ylabel('Number of Queries')
    axes[0].set_title(f'Attention Entropy Distribution (Layer {layer_idx})')
    axes[0].legend()
    
    # 子图2：熵的排序图
    sorted_entropy = np.sort(entropy.cpu().numpy())
    axes[1].plot(sorted_entropy, 'b-', linewidth=1.5)
    axes[1].axhline(y=max_entropy, color='red', linestyle='--', label=f'Max entropy')
    axes[1].fill_between(
        range(len(sorted_entropy)), 
        sorted_entropy, 
        max_entropy, 
        alpha=0.3, 
        color='blue',
        label='Gap to uniform'
    )
    axes[1].set_xlabel('Query Index (sorted)')
    axes[1].set_ylabel('Entropy')
    axes[1].set_title(f'Sorted Attention Entropy (Layer {layer_idx})')
    axes[1].legend()
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    # 返回统计信息
    return {
        'mean_entropy': entropy.mean().item(),
        'max_entropy': max_entropy,
        'mean_gap_to_uniform': max_entropy - entropy.mean().item(),
        'fraction_near_uniform': (entropy > 0.9 * max_entropy).float().mean().item(),
    }


def visualize_top_k_attention(
    attn_weights,           # (num_query, M) 平均后的权重
    k=5,
    save_path=None,
    layer_idx=0,
):
    """
    可视化每个 query 关注最多的 top-k 个 SD map tokens
    """
    num_query = attn_weights.shape[0]
    
    # 选取 16 个代表性 query
    if num_query > 16:
        indices = np.linspace(0, num_query-1, 16, dtype=int)
    else:
        indices = range(num_query)
    
    fig, axes = plt.subplots(4, 4, figsize=(16, 12))
    axes = axes.flatten()
    
    for i, q_idx in enumerate(indices):
        weights = attn_weights[q_idx].cpu().numpy()
        top_k_indices = np.argsort(weights)[-k:][::-1]
        top_k_weights = weights[top_k_indices]
        
        colors = plt.cm.Reds(top_k_weights / top_k_weights.max())
        axes[i].barh(range(k), top_k_weights, color=colors)
        axes[i].set_yticks(range(k))
        axes[i].set_yticklabels([f'Token {idx}' for idx in top_k_indices], fontsize=8)
        axes[i].set_title(f'Query {q_idx}', fontsize=10)
        axes[i].invert_yaxis()
    
    if save_path:
        plt.suptitle(f'Top-{k} Attended SD Map Tokens per Query (Layer {layer_idx})')
        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()


def visualize_heatmap_comparison(
    sd_tokens_with_noise,    # 有噪声的
    sd_tokens_without_noise, # 无噪声的
    save_path,
):
    """
    对比有/无噪声时的注意力热力图
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    for ax, data, title in zip(
        axes, 
        [sd_tokens_with_noise, sd_tokens_without_noise],
        ['With GPS Noise', 'Without Noise']
    ):
        im = ax.imshow(data.cpu().numpy(), aspect='auto', cmap='viridis')
        ax.set_title(title)
        ax.set_xlabel('SD Map Token Index')
        ax.set_ylabel('Query Index')
        plt.colorbar(im, ax=ax, fraction=0.046)
    
    plt.suptitle('Cross-Attention Weights Comparison')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()