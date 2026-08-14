import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns



class LossVisualizer:
    """
    Visualize loss changes during training.
    Supports 4 losses: total loss, NCE loss, task loss, and L1 regularization loss.
    """

    def __init__(self, figsize=(14, 10)):
        self.figsize = figsize
        self.losses = {
            'total_loss': [],      # (train_loss / num)
            'loss_nce': [],        # (loss_nce_avg / num)
            'loss_task': [],       # (loss_task_avg / num)
            'loss_l1': []          # (loss_L1_avg / num)
        }
        self.epochs = []

        # Set plot style
        sns.set_style("whitegrid")
        plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'SimHei', 'Arial']
        plt.rcParams['axes.unicode_minus'] = False

    def add_epoch_losses(self, epoch, total_loss, loss_nce, loss_task, loss_l1=0.0):
        """
        Add loss data for a single epoch.
        Args:
            epoch: epoch index
            total_loss: total loss (train_loss / num)
            loss_nce: NCE loss (loss_nce_avg / num)
            loss_task: task loss (loss_task_avg / num)
            loss_l1: L1 regularization loss (loss_L1_avg / num)
        """
        self.epochs.append(epoch)
        self.losses['total_loss'].append(total_loss)
        self.losses['loss_nce'].append(loss_nce)
        self.losses['loss_task'].append(loss_task)
        self.losses['loss_l1'].append(loss_l1)

    def plot_all_losses(self, save_path='loss_curves.png', title='Training Losses', show=True):
        """
        Plot curves for all 4 losses.

        Args:
            save_path: path to save the figure
            title: chart title
            show: whether to display the figure
        """
        fig, ax = plt.subplots(figsize=self.figsize)

        # Define colors and line styles
        colors = {
            'total_loss': '#E74C3C',      # red
            'loss_task': '#3498DB',       # blue
            'loss_nce': '#2ECC71',        # green
            'loss_l1': '#F39C12'          # orange
        }

        labels = {
            'total_loss': 'Total Loss',
            'loss_task': 'Task Loss',
            'loss_nce': 'NCE Loss',
            'loss_l1': 'L1 Regularization'
        }

        # Plot all loss curves
        for loss_name, loss_values in self.losses.items():
            if loss_values:  # skip if no data
                ax.plot(self.epochs, loss_values,
                       color=colors[loss_name],
                       label=labels[loss_name],
                       linewidth=2.5,
                       marker='o',
                       markersize=4,
                       alpha=0.8)

        ax.set_xlabel('Epoch', fontsize=13, fontweight='bold')
        ax.set_ylabel('Loss Value', fontsize=13, fontweight='bold')
        ax.set_title(title, fontsize=15, fontweight='bold', pad=20)
        ax.legend(fontsize=12, loc='best', framealpha=0.9)
        ax.grid(True, alpha=0.3)

        # Beautify axes
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ Figure saved to: {save_path}")

        if show:
            plt.show()

        return fig, ax

    def get_statistics(self):
        """
        Get statistics for all losses.

        Returns:
            stats dictionary
        """
        stats = {}

        for loss_name, loss_values in self.losses.items():
            if loss_values:
                loss_array = np.array(loss_values)
                stats[loss_name] = {
                    'min': float(np.min(loss_array)),
                    'max': float(np.max(loss_array)),
                    'mean': float(np.mean(loss_array)),
                    'std': float(np.std(loss_array)),
                    'final': float(loss_array[-1]),
                    'improvement': float(loss_array[0] - loss_array[-1]) if len(loss_array) > 1 else 0.0
                }

        return stats

    def print_statistics(self):
        """
        Print statistics for all losses.
        """
        stats = self.get_statistics()

        print("\n" + "="*70)
        print("Loss Statistics".center(70))
        print("="*70)

        for loss_name, loss_stats in stats.items():
            label_map = {
                'total_loss': 'Total Loss',
                'loss_task': 'Task Loss',
                'loss_nce': 'NCE Loss',
                'loss_l1': 'L1 Regularization'
            }
            print(f"\n{label_map.get(loss_name, loss_name)}:")
            print(f"  Min:         {loss_stats['min']:.6f}")
            print(f"  Max:         {loss_stats['max']:.6f}")
            print(f"  Mean:        {loss_stats['mean']:.6f}")
            print(f"  Std:         {loss_stats['std']:.6f}")
            print(f"  Final:       {loss_stats['final']:.6f}")
            print(f"  Improvement: {loss_stats['improvement']:.6f}")

        print("\n" + "="*70 + "\n")


# Usage example
if __name__ == "__main__":
    # Create visualizer
    visualizer = LossVisualizer(figsize=(14, 10))

    # Example 1: manually add data
    print("="*70)
    print("Example 1: manually add training data")
    print("="*70)

    # Simulate 100 epochs of training data
    np.random.seed(42)
    epochs = np.arange(1, 101)
    total_losses = 1.0 - 0.7 * (1 - np.exp(-epochs/20)) + np.random.normal(0, 0.02, 100)
    task_losses = 0.8 - 0.5 * (1 - np.exp(-epochs/15)) + np.random.normal(0, 0.01, 100)
    nce_losses = 0.15 - 0.1 * (1 - np.exp(-epochs/25)) + np.random.normal(0, 0.005, 100)
    l1_losses = 0.05 - 0.03 * (1 - np.exp(-epochs/30)) + np.random.normal(0, 0.003, 100)

    for epoch, tl, nl, tl_val, l1l in zip(epochs, total_losses, nce_losses, task_losses, l1_losses):
        visualizer.add_epoch_losses(epoch, tl, nl, tl_val, l1l)

    # Generate all visualizations
    print("\nGenerating visualization figures...")
    visualizer.plot_all_losses(save_path='example_loss_all.png')

    # Print statistics
    visualizer.print_statistics()

    print("\n✓ All example files generated!")
