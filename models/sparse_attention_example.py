"""
Brain network sparse attention usage example.

This file demonstrates how to use the newly implemented sparse attention
mechanism based on brain network structure.
"""

import torch
import numpy as np
from attn import AttentionLayer, create_brain_network_sparse_mask
import matplotlib.pyplot as plt


def visualize_sparse_mask(num_rois=200, num_rand_blocks=10, seed=42):
    """
    Visualize the sparse attention mask. ROIs of the same network are grouped
    together and separated by red lines.
    """
    # Define ROI groups for 9 brain networks
    net0 = np.array([0, 3, 9, 15, 17, 23, 25, 30, 31, 32, 35, 36, 44, 58, 59, 60, 67, 92, 106, 110, 126, 128])
    net1 = np.array([1, 4, 13, 18, 22, 29, 37, 40, 48, 51, 52, 54, 55, 56, 57, 62, 63, 76, 95, 96])
    net2 = np.array([2, 5, 7, 8, 12, 14, 16, 19, 21, 24, 26, 28, 33, 34, 38, 42, 46, 47, 64, 65, 72, 82, 87, 91, 100, 132, 136])
    net3 = np.array([10, 39, 49, 50, 53, 73, 75, 77, 80, 81, 88, 89, 94, 102, 105, 122, 130, 133, 146, 154, 163, 164, 177])
    net4 = np.array([11, 20, 27, 41, 69, 70, 71, 74, 78, 83, 84, 86, 90, 97, 107, 117, 121, 123, 124, 140, 153, 159, 160, 162, 167, 170, 174, 181, 189])
    net5 = np.array([43, 45, 61, 98, 103, 131, 134, 141, 142, 143, 145, 149, 152, 156, 157, 168, 171, 198])
    net6 = np.array([111, 116, 119, 135, 148, 151, 158, 161, 165, 173, 176, 178, 180, 182, 185, 187, 188, 190, 191, 192, 193, 199])
    net7 = np.array([68, 85, 93, 104, 108, 112, 113, 118, 120, 129, 139, 147, 150, 155, 175, 179, 183, 194, 195])
    net8 = np.array([6, 66, 79, 99, 101, 109, 114, 115, 125, 127, 137, 138, 144, 166, 169, 172, 184, 186, 196, 197])
    
    nets = [net0, net1, net2, net3, net4, net5, net6, net7, net8]
    
    # Create original mask
    mask = create_brain_network_sparse_mask(
        num_rois=num_rois,
        num_rand_blocks=num_rand_blocks,
        seed=seed
    )
    
    # Build ROI reorder index: place ROIs of the same network together
    reordered_indices = []
    network_boundaries = [0]  # network boundary positions
    
    for net in nets:
        reordered_indices.extend(net.tolist())
        network_boundaries.append(len(reordered_indices))
    
    reordered_indices = np.array(reordered_indices)
    
    # Reorder the mask matrix
    mask_reordered = mask[reordered_indices, :][:, reordered_indices]
    
    # Sparsity stats
    total_connections = num_rois * num_rois
    active_connections = mask.sum()
    sparsity = 1 - (active_connections / total_connections)
    
    print(f"Total connections: {total_connections}")
    print(f"Active connections: {active_connections}")
    print(f"Sparsity: {sparsity:.2%}")
    print(f"Average connections per ROI: {active_connections / num_rois:.2f}")
    
    # Visualize the reordered mask matrix
    fig, ax = plt.subplots(figsize=(12, 12))
    
    # Plot the mask
    im = ax.imshow(mask_reordered, cmap='binary', interpolation='nearest', aspect='equal')
    
    # Add network separators (red)
    for boundary in network_boundaries[1:-1]:  # exclude first and last boundary
        ax.axhline(y=boundary - 0.5, color='red', linewidth=2, linestyle='-')
        ax.axvline(x=boundary - 0.5, color='red', linewidth=2, linestyle='-')
    
    # Add network labels
    for i, (start, end) in enumerate(zip(network_boundaries[:-1], network_boundaries[1:])):
        mid_point = (start + end) / 2
        # Place network id on the diagonal
        ax.text(mid_point, mid_point, f'Net{i}', 
                ha='center', va='center', 
                fontsize=10, fontweight='bold',
                bbox=dict(boxstyle='round', facecolor='yellow', alpha=0.7))
    
    # Axis labels
    ax.set_xlabel('ROI Index (To) - Reordered by Network', fontsize=12)
    ax.set_ylabel('ROI Index (From) - Reordered by Network', fontsize=12)
    ax.set_title('Brain Network Sparse Attention Mask\n(Reordered by Network)', fontsize=14, fontweight='bold')
    
    # Colorbar
    cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label('Connection (1=keep, 0=mask)', rotation=270, labelpad=20, fontsize=11)
    
    # Add network boundary info to legend
    legend_text = "Network groups:\n"
    for i, net in enumerate(nets):
        legend_text += f"Net-{i}: {len(net)} ROIs\n"
    
    ax.text(1.15, 0.5, legend_text, transform=ax.transAxes,
            fontsize=9, verticalalignment='center',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.tight_layout()
    plt.savefig('sparse_attention_mask_reordered.png', dpi=150, bbox_inches='tight')
    print("Reordered mask visualization saved to sparse_attention_mask_reordered.png")
    
    return mask, mask_reordered, reordered_indices


def example_usage_sparse():
    """
    Sparse attention usage example: enable brain-network-based sparse attention.
    """
    print("\n=== Sparse Attention Usage Example ===")
    
    # Parameters
    batch_size = 32
    seq_len = 200  # number of ROIs
    d_model_qk = 256
    d_model_v = 256
    n_heads = 8
    num_rand_blocks = 10  # extra random connections per ROI
    
    # Create AttentionLayer (sparse attention enabled)
    attn_layer = AttentionLayer(
        d_model_qk=d_model_qk,
        d_model_v=d_model_v,
        n_heads=n_heads,
        use_sparse=True,  # enable sparse attention
        num_rois=seq_len,
        num_rand_blocks=num_rand_blocks,
        seed=42  # random seed for reproducibility
    )
    
    # Create input data
    queries = torch.randn(batch_size, seq_len, d_model_qk)
    keys = torch.randn(batch_size, seq_len, d_model_qk)
    values = torch.randn(batch_size, seq_len, d_model_v)
    
    # Forward pass
    output, attention_weights = attn_layer(queries, keys, values, batch=batch_size)
    
    print(f"Output shape: {output.shape}")
    print(f"Attention weight shape: {attention_weights.shape}")
    
    # Check sparsity of attention weights
    # Note: masked positions are set to -inf so after softmax they are ~0
    attention_np = attention_weights.detach().numpy()
    threshold = 1e-5
    sparse_ratio = (attention_np < threshold).sum() / attention_np.size
    print(f"Ratio of attention weights near 0: {sparse_ratio:.2%}")


def analyze_network_structure():
    """
    Analyze brain network structure and sparsity pattern.
    """
    print("\n=== Analyze Brain Network Structure ===")
    
    # Define ROI groups for 9 brain networks
    net0 = [0, 3, 9, 15, 17, 23, 25, 30, 31, 32, 35, 36, 44, 58, 59, 60, 67, 92, 106, 110, 126, 128]
    net1 = [1, 4, 13, 18, 22, 29, 37, 40, 48, 51, 52, 54, 55, 56, 57, 62, 63, 76, 95, 96]
    net2 = [2, 5, 7, 8, 12, 14, 16, 19, 21, 24, 26, 28, 33, 34, 38, 42, 46, 47, 64, 65, 72, 82, 87, 91, 100, 132, 136]
    net3 = [10, 39, 49, 50, 53, 73, 75, 77, 80, 81, 88, 89, 94, 102, 105, 122, 130, 133, 146, 154, 163, 164, 177]
    net4 = [11, 20, 27, 41, 69, 70, 71, 74, 78, 83, 84, 86, 90, 97, 107, 117, 121, 123, 124, 140, 153, 159, 160, 162, 167, 170, 174, 181, 189]
    net5 = [43, 45, 61, 98, 103, 131, 134, 141, 142, 143, 145, 149, 152, 156, 157, 168, 171, 198]
    net6 = [111, 116, 119, 135, 148, 151, 158, 161, 165, 173, 176, 178, 180, 182, 185, 187, 188, 190, 191, 192, 193, 199]
    net7 = [68, 85, 93, 104, 108, 112, 113, 118, 120, 129, 139, 147, 150, 155, 175, 179, 183, 194, 195]
    net8 = [6, 66, 79, 99, 101, 109, 114, 115, 125, 127, 137, 138, 144, 166, 169, 172, 184, 186, 196, 197]
    
    nets = [net0, net1, net2, net3, net4, net5, net6, net7, net8]
    
    print(f"Total brain networks: {len(nets)}")
    for i, net in enumerate(nets):
        print(f"Network {i}: {len(net)} ROIs")
        if i == 1:
            print(f"  -> Net-{i} is the global network, connected to all other ROIs")
    
    # Connection pattern stats
    mask = create_brain_network_sparse_mask(num_rois=200, num_rand_blocks=10, seed=42)
    
    print("\nConnection pattern stats:")
    print(f"1. Global connections (Net-1): {len(net1)} ROIs x 200 = {len(net1) * 200 * 2 - len(net1) * len(net1)} connections")
    
    intra_network_connections = 0
    for net in nets:
        intra_network_connections += len(net) * len(net)
    print(f"2. Intra-network connections: {intra_network_connections} connections")
    
    total_connections = mask.sum()
    random_connections = total_connections - (len(net1) * 200 * 2 - len(net1) * len(net1)) - (intra_network_connections - len(net1) * len(net1))
    print(f"3. Random connections: ~{random_connections} connections")


if __name__ == "__main__":
    # 1. Visualize sparse mask (reordered version)
    print("=" * 60)
    print("1. Visualize sparse attention mask (reordered by network)")
    print("=" * 60)
    mask, mask_reordered, reordered_indices = visualize_sparse_mask(num_rois=200, num_rand_blocks=10, seed=42)
    
    # 2. Analyze network structure
    analyze_network_structure()
    
    # 4. Sparse attention usage example
    example_usage_sparse()
    
    print("\n" + "=" * 60)
    print("All examples completed!")
    print("=" * 60)
