import os
import random

import torch.nn as nn
import numpy as np
import torch
import json
import xlrd
import xlwt
from xlutils.copy import copy
from einops import rearrange
from sklearn.preprocessing import StandardScaler
import torch.nn.functional as F
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns



class LossVisualizer:
    """
    Visualize loss curves during training.
    Supports 4 losses: total, NCE, task, and L1 regularization.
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
        Add losses for a single epoch.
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
        Plot all 4 loss curves.

        Args:
            save_path: save path
            title: chart title
            show: whether to display the chart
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
            if loss_values:  # check for data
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

        # Style axes
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Chart saved to: {save_path}")

        if show:
            plt.show()

        return fig, ax
    
    
    def plot_subplots(self, save_path='loss_subplots.png', show=True):
        """
        Plot subplots for the 4 losses.

        Args:
            save_path: save path
            show: whether to display the chart
        """
        fig, axes = plt.subplots(2, 2, figsize=self.figsize)
        fig.suptitle('Training Losses Over Epochs', fontsize=16, fontweight='bold', y=1.00)

        loss_configs = [
            ('total_loss', 'Total Loss', '#E74C3C', axes[0, 0]),
            ('loss_task', 'Task Loss', '#3498DB', axes[0, 1]),
            ('loss_nce', 'NCE Loss', '#2ECC71', axes[1, 0]),
            ('loss_l1', 'L1 Regularization', '#F39C12', axes[1, 1])
        ]

        for loss_name, label, color, ax in loss_configs:
            loss_values = self.losses[loss_name]
            if loss_values:
                ax.plot(self.epochs, loss_values,
                       color=color,
                       linewidth=2.5,
                       marker='o',
                       markersize=5,
                       alpha=0.8)

                # Fill the area under the curve
                ax.fill_between(self.epochs, loss_values, alpha=0.2, color=color)

                # Mark the minimum value
                min_idx = np.argmin(loss_values)
                min_val = loss_values[min_idx]
                min_epoch = self.epochs[min_idx]
                ax.scatter([min_epoch], [min_val], color=color, s=100, zorder=5,
                          marker='*', edgecolors='black', linewidth=1)
                ax.text(min_epoch, min_val, f'  min={min_val:.4f}',
                       fontsize=10, va='bottom', ha='left')

            ax.set_xlabel('Epoch', fontsize=11, fontweight='bold')
            ax.set_ylabel('Loss Value', fontsize=11, fontweight='bold')
            ax.set_title(label, fontsize=12, fontweight='bold', pad=10)
            ax.grid(True, alpha=0.3)
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)

        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Subplots saved to: {save_path}")

        if show:
            plt.show()

        return fig, axes
    

import warnings
from tqdm import tqdm
import numpy as np
import torch
import torch.nn

def get_FC(data):
    valid_fc = []
    bad_subjects = []
    num=0
    for i in tqdm(range(data.shape[0]), desc="Computing FC matrices"):
        with warnings.catch_warnings():
            warnings.filterwarnings('error')

            try:
                fc=np.corrcoef(data[i].T)
                valid_fc.append(fc)
                num+=1

            except (RuntimeWarning, FloatingPointError):
                print(f" RuntimeWarning skipping subject {i}")
                bad_subjects.append(i)
                continue
    FC=np.array(valid_fc)
    is_in_range = np.all((FC >= -1) & (FC <= 1))
    print(f'FC={FC.shape}  num={num}  all values in [-1, 1]: {is_in_range}')
    FC_average=np.mean(FC, axis=0)
    return FC_average


def SVD_sub(data_matrix,k):
    U, s, Vh = np.linalg.svd(data_matrix, full_matrices=False)
    # U: [200, 200], s: [200], Vh: [200, 200]
    # Select the top-k principal components (by descending singular values)
    U_k = U[:, :k]       # [200, 16]
    s_k = s[:k]          # [16]
    Vh_k = Vh[:k, :]     # [16, 200]
    # Reduced data matrix (right-multiply by V_k^T, preserves row-wise semantics)
    reduced_data = data_matrix @ Vh_k.T  # [200, 16]
    reduced_data=torch.from_numpy(reduced_data).float()
    reduced_data=reduced_data.unsqueeze(0).unsqueeze(2)
    return reduced_data

def SVD(ts,k1=16,k2=32,use_patch2=True):  #(N,ts,ROI)
    data_matrix=get_FC(ts)
    reduced_data1=SVD_sub(data_matrix,k1)
    if use_patch2:
        reduced_data2=SVD_sub(data_matrix,k2)
    else:
        reduced_data2=None

    if use_patch2 is True:
        print(f"reduced matrix shape reduced_data1={reduced_data1.shape}  reduced_data2={reduced_data2.shape}")
    else:
        print(f'reduced matrix shape reduced_data1={reduced_data1.shape}   patch2 not used')
    return reduced_data1,reduced_data2

              
        
class NCELoss(nn.Module):
    def __init__(self, a=0.5,b=0.5,temperature=0.1,task="r"):
        super().__init__()
        self.temperature = temperature  # temperature scaling for similarity
        self.a=a
        self.b=b
        self.task=task

    def forward(self,y1,y2, z1, z2,Y):
        #y1=torch.Size([32])  y2=torch.Size([32])  z1=torch.Size([32, 768])  z2=torch.Size([32, 768]) Y=torch.Size([32])
        """
        Compute the InfoNCE (NT-Xent) contrastive loss.
        Args:
            z1: branch-1 output, (batch_size, feature_dim) = (32, 768)
            z2: branch-2 output, (batch_size, feature_dim) = (32, 768)
        Returns:
            loss: contrastive loss value
        """
        if z2 is not None:
            batch_size = z1.size(0)

            # Normalize feature vectors (important)
            z1 = F.normalize(z1, dim=1)  # (32, 768)
            z2 = F.normalize(z2, dim=1)  # (32, 768)

            # Compute similarity matrix (cosine similarity)
            sim_matrix = torch.mm(z1, z2.T) / self.temperature  # (32, 32)

            # Build positive/negative labels
            labels = torch.arange(batch_size).to(z1.device)  # [0, 1, 2, ..., 31]

            # Symmetric loss (swap z1 and z2)
            loss_i = F.cross_entropy(sim_matrix, labels)      # z1 as query, z2 as key
            loss_j = F.cross_entropy(sim_matrix.T, labels)    # z2 as query, z1 as key
            loss = (loss_i + loss_j) / 2                      # averaged loss
        else:
            loss=0

        if self.task=="r":
            mse_loss = nn.MSELoss(size_average=False)
            if y2 is not None:
                loss_task=(mse_loss(y1, Y)+mse_loss(y2, Y))/2
                total_loss= 0.01*loss_task+loss
            else:
                loss_task=mse_loss(y1, Y)
                total_loss= loss_task
        else:
            bce_loss = nn.BCELoss(size_average=False)
            if y2 is not None:
                loss_task=(bce_loss(y1, Y)+bce_loss(y2, Y))/2
                # total_loss=self.a*loss +  self.b*loss_task
                total_loss=loss + loss_task
            else:
                loss_task=bce_loss(y1, Y)
                total_loss= loss_task


        return total_loss,loss, loss_task

import numpy as np
import torch
import random

def random_patch_division(
    data, 
    patch_num, 
    patch_length, 
    min_overlap_ratio=0.1, 
    max_overlap_ratio=0.5
):
    """
    Generate patches in temporal order, with overlap ratio between [min, max]
    sampled randomly for adjacent patches.

    Args:
        data: input tensor (subjects, time_points, features)
        patch_num: number of patches per subject
        patch_length: temporal length of each patch
        min_overlap_ratio: minimum overlap ratio (default 0.1)
        max_overlap_ratio: maximum overlap ratio (default 0.5)

    Returns:
        patches: shape (subjects, patch_num, patch_length, features)
    """
    device = data.device
    data_np = data.cpu().numpy()
    subjects, time_points, feat_dim = data_np.shape
    patches = []

    # Compute min and max step sizes
    max_step = int(patch_length * (1 - min_overlap_ratio))  # max step (guarantees min overlap)
    min_step = int(patch_length * (1 - max_overlap_ratio))  # min step (guarantees max overlap)

    for sub in range(subjects):
        subject_data = data_np[sub]  # (time_points, features)
        sub_patches = []

        # Check whether division is feasible
        required_length = (patch_num - 1) * min_step + patch_length
        if required_length > time_points:
            raise ValueError(
                f"Cannot divide into {patch_num} patches, required length={required_length} > actual length={time_points}"
            )

        # Generate the first patch (starting at time origin)
        starts = [0]
        sub_patches.append(subject_data[0:patch_length])

        # Generate subsequent patches
        for i in range(1, patch_num):
            # Randomly pick a step size (between min_step and max_step)
            step = random.randint(min_step, max_step)
            new_start = starts[-1] + step
            new_start = min(new_start, time_points - patch_length)  # avoid out of bounds

            # If step requirement cannot be met, move as close to the end as possible
            if new_start + patch_length > time_points:
                new_start = time_points - patch_length

            starts.append(new_start)
            sub_patches.append(subject_data[new_start: new_start + patch_length])

        patches.append(np.stack(sub_patches))
        all_patch=torch.from_numpy(np.stack(patches)).to(device)
    print(f' patch division done, all_patch={all_patch.shape}')

    return all_patch


def adjust_learning_rate(optimizer, epoch, args):
    if args.lradj == 'type1':
        lr_adjust = {2: args.learning_rate * 0.5 ** 1, 4: args.learning_rate * 0.5 ** 2,
                     6: args.learning_rate * 0.5 ** 3, 8: args.learning_rate * 0.5 ** 4,
                     10: args.learning_rate * 0.5 ** 5}
    elif args.lradj == 'type2':
        lr_adjust = {10: args.learning_rate * 0.5 ** 1, 20: args.learning_rate,
                     50: args.learning_rate * 0.5 ** 2, 80: args.learning_rate * 0.5 ** 3,
                     100: args.learning_rate * 0.5 ** 4}
    else:
        lr_adjust = {}
    if epoch in lr_adjust.keys():
        lr = lr_adjust[epoch]
        for param_group in optimizer.param_groups:
            param_group['lr'] = lr
        print('Updating learning rate to {}'.format(lr))


class EarlyStopping:
    def __init__(self, patience=7, verbose=False, measure="loss", delta=0):
        self.patience = patience
        self.verbose = verbose
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.val_loss_min = np.inf
        self.delta = delta
        self.measure = measure

    def __call__(self, val_loss, model, path):

        if self.measure == "loss":
            score = -val_loss
        else:
            score = val_loss

        if self.best_score is None:
            self.best_score = score
            self.save_checkpoint(val_loss, model, path)

        elif score < self.best_score + self.delta:
            self.counter += 1
            print(f'EarlyStopping counter: {self.counter} out of {self.patience}')
            if self.counter >= self.patience:
                self.early_stop = True

        else:
            self.best_score = score
            self.save_checkpoint(val_loss, model, path)
            self.counter = 0

    def save_checkpoint(self, val_loss, model, path):
        if self.verbose:
            if self.measure == "loss":
                print(f'Validation loss decreased ({self.val_loss_min:.6f} --> {val_loss:.6f}).  Saving model ...')
            else:
                print(f'Validation cor/acc increased ({self.val_loss_min:.6f} --> {val_loss:.6f}).  Saving model ...')

        torch.save(model.state_dict(), path + '/' + 'checkpoint.pth')
        self.val_loss_min = val_loss


def Standard(train_X, vali_X, test_X):
    for i in range(train_X.shape[1]):  # standardize, per time point across all subjects and ROIs
        scaler = StandardScaler()
        scaler.fit(train_X[:, i, :])
        train_X[:, i, :] = torch.tensor(scaler.transform(train_X[:, i, :]))
        vali_X[:, i, :] = torch.tensor(scaler.transform(vali_X[:, i, :]))
        test_X[:, i, :] = torch.tensor(scaler.transform(test_X[:, i, :]))
    return train_X, vali_X, test_X


def load_args(filename):
    with open(filename, 'r') as f:
        args = json.load(f)
    return args


def string_split(str_for_split):
    str_no_space = str_for_split.replace(' ', '')
    str_split = str_no_space.split(',')
    value_list = [eval(x) for x in str_split]

    return value_list


def pearson_correlation(x, y):
    # Compute means of x and y
    mean_x = torch.mean(x)
    mean_y = torch.mean(y)

    # Compute covariance of x and y
    cov_xy = torch.mean((x - mean_x) * (y - mean_y))

    # Compute standard deviations
    std_x = torch.std(x)
    std_y = torch.std(y)

    # Compute Pearson correlation coefficient
    pearson_corr = cov_xy / (std_x * std_y)

    return pearson_corr


def cor_loss(true, pred):
    return torch.mean((pred - true) ** 2) - 100 * pearson_correlation(true, pred)


def roi_att_save(A_list, path):
    """
    Average over all segments; all heads stored in one folder.
    A_roi_list: batch_num, [batch*seg_num, head, roi, roi]
    path: ../fold_k/
    save: batch_num/sample/block/head_1.npy, where each is (roi, roi)
    """
    print("saving...")
    batch_num = len(A_list)
    for i in range(batch_num):  # batch
        att_maps = A_list[i].detach().cpu().numpy()  # [roi*seg_num, head, roi, roi]
        seg_num, head, row, col = att_maps.shape

        # Save all heads into one folder
        filepath = os.path.join(path, "batch_" + str(i + 1))
        if not os.path.exists(filepath):
            os.makedirs(filepath)

        for h in range(head):  # head
            # Average over all segments
            attention_map = att_maps[0, h, :, :]  # roi, roi

            for s in range(1, seg_num):  # seg_num
                attention_map += att_maps[s, h, :, :]
                print(attention_map.shape)
            attention_map = attention_map / seg_num
            filename = "head_" + str(h + 1) + ".npy"
            np.save(os.path.join(filepath, filename), attention_map)


def batch_att_save(roi, A_list, path):
    """
    For each batch, save all-segment all-head matrices; all ROIs of each patch
    are stored in one folder.
    roi: number of ROIs
    A_batch_list: batch_num, [block, roi*seg_num, head, batch, batch] -> sample/batch, batch, batch
    path: ../fold_k/
    save: batch_num/block/head/patch/roi_1.npy
    """
    print("saving...")
    batch_num = len(A_list)
    for i in range(batch_num):  # batch
        att_maps = torch.stack(A_list[i]).detach().cpu().numpy()  # [block, roi*seg_num, head, batch, batch]
        att_maps = rearrange(att_maps, 'block (ts_d seg_num) h row col -> block ts_d seg_num h row col', ts_d=roi)
        block, roi, seg, head, row, col = att_maps.shape

        for b in range(block):  # block

            for h in range(head):  # head

                for s in range(seg):  # time seg

                    # Save all ROIs of each time slice in one folder
                    filepath = os.path.join(path, "batch_" + str(i + 1), "block_" + str(b + 1), "head_" + str(h + 1),
                                            "patch_" + str(s + 1))
                    if not os.path.exists(filepath):
                        os.makedirs(filepath)

                    for r in range(roi):
                        att_map = att_maps[b, r, s, h, :, :]
                        # print(att_map.shape)
                        filename = "roi_" + str(r + 1) + ".npy"
                        np.save(os.path.join(filepath, filename), att_map)


def set_random_seed(seed):
    """
    Set all random seeds to ensure reproducibility.
    """
    import random
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)  # for multi-GPU
        # Ensure deterministic CUDA operations
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    print(f"Random seed set to: {seed}")


def shuffle(X_data, Y_data, ID_data,seed):
    Y_data = Y_data.reshape(Y_data.shape[0])
    ID_data = ID_data.reshape(ID_data.shape[0])

    index = [j for j in range(len(X_data))]
    random.seed(seed)
    random.shuffle(index)
    X_data = X_data[index]
    Y_data = Y_data[index]
    ID_data=ID_data[index]

    # # Save index
    # index_path = "./indexes/NKI-gender/" + formatted_time
    # if not os.path.exists(index_path):
    #     os.makedirs(index_path)
    # with open(index_path + "/nki-gender-index.txt", 'w') as file:
    #     for item in index:
    #         file.write("%s\n" % item)

    return X_data, Y_data,ID_data


def avg_std(Y_data):
    """
    Compute mean and standard deviation.
    """

    avg = np.mean(Y_data)
    std = np.std(Y_data)

    return avg, std


def count_parameters(model, bytes_per_param=4):
    # Total number of parameters in the model
    total_params = sum(p.numel() for p in model.parameters())
    total_params_memory_size = total_params * bytes_per_param
    # Count parameters that require gradients (trainable)
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    trainable_params_memory_size = trainable_params * bytes_per_param

    print(f'Total parameters| {total_params}')
    print(f'total_params_memory_size| {total_params_memory_size / (1024 * 1024):.2f} MB')
    print(f'Total trainable parameters| {trainable_params}')
    print(f'trainable_params_memory_size| {trainable_params_memory_size / (1024 * 1024):.2f} MB')


def count_memory(step, device):
    # # Process memory usage
    # process = psutil.Process()
    # current_memory = process.memory_info().rss
    # print(step, ": ", f"memory usage: {current_memory / (1024 ** 3):.4f} GB")

    # PyTorch GPU memory
    """
    A PyTorch cache buffer is allocated on the GPU = tensor memory + unused buffer.
    torch.cuda.memory_allocated(): buffer occupied by tensors.
    torch.cuda.memory_reserved(): total buffer.
    del tensor: frees the space used by a temporary variable within the buffer.
    torch.cuda.empty_cache(): clears unused buffer, but cannot release in-use memory.
    Note: when data and model are not yet on CUDA, the PyTorch buffer is 0.
    """

    print(step + " |", f"tensor memory usage: {torch.cuda.memory_allocated(device=device) / (1024 ** 3):.4f} GB")
    print(step + " |", f"pytorch cache memory: {torch.cuda.memory_reserved(device=device) / (1024 ** 3):.4f} GB")

def write_row(sheet, row_ind, data_list):
    """Write a list to row_ind row of an excel sheet"""

    row = sheet.row(row_ind)
    for col_ind, col_value in enumerate(data_list):
        row.write(col_ind, col_value)
    return

def write_table_to_sheet(table, work_book, sheet_name=None):
    """Writes a table implemented as a list of lists to an excel sheet in the given work book object"""

    sheet = work_book.add_sheet(sheet_name)

    for row_ind, row_list in enumerate(table):
        write_row(sheet, row_ind, row_list)

    return work_book

def export_record(filepath, values):
    """Adds a list of values as a bottom row of a table in a given excel file"""

    read_book = xlrd.open_workbook(filepath, formatting_info=True)
    read_sheet = read_book.sheet_by_index(0)
    last_row = read_sheet.nrows

    work_book = copy(read_book)
    sheet = work_book.get_sheet(0)
    write_row(sheet, last_row, values)
    work_book.save(filepath)

def register_record(filepath, timestamp, dataset_name, setting, best_metrics):
    """
    save to excel
    """
    metrics_names, metrics_values = zip(*best_metrics.items())
    row_values = [timestamp, setting, dataset_name] + list(metrics_values)

    if not os.path.exists(filepath):  # Create a records file for the first time
        print("Records file '{}' does not exist! Creating new file ...".format(filepath))
        directory = os.path.dirname(filepath)
        if len(directory) and not os.path.exists(directory):
            os.makedirs(directory)

        header = ["Timestamp", "Setting", "Name"] + [m for m in metrics_names]

        book = xlwt.Workbook()  # excel work book
        book = write_table_to_sheet([header, row_values], book, sheet_name="records")
        book.save(filepath)

    else:
        try:
            export_record(filepath, row_values)
        except Exception as x:
            alt_path = os.path.join(os.path.dirname(filepath), "record_" + dataset_name)
            print("Failed saving in: '{}'! Will save here instead: {}".format(filepath, alt_path))
            export_record(alt_path, row_values)
            filepath = alt_path

    print("Exported performance record to '{}'".format(filepath))





import torch
import os
import numpy as np
import scipy.io as sio
from datetime import datetime
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import torch

# Define ROI groupings for 9 brain networks
NET_DEFINITIONS = {
    'net0': np.array([0, 3, 9, 15, 17, 23, 25, 30, 31, 32, 35, 36, 44, 58, 59, 60, 67, 92, 106, 110, 126, 128]),
    'net1': np.array([1, 4, 13, 18, 22, 29, 37, 40, 48, 51, 52, 54, 55, 56, 57, 62, 63, 76, 95, 96]),
    'net2': np.array([2, 5, 7, 8, 12, 14, 16, 19, 21, 24, 26, 28, 33, 34, 38, 42, 46, 47, 64, 65, 72, 82, 87, 91, 100, 132, 136]),
    'net3': np.array([10, 39, 49, 50, 53, 73, 75, 77, 80, 81, 88, 89, 94, 102, 105, 122, 130, 133, 146, 154, 163, 164, 177]),
    'net4': np.array([11, 20, 27, 41, 69, 70, 71, 74, 78, 83, 84, 86, 90, 97, 107, 117, 121, 123, 124, 140, 153, 159, 160, 162, 167, 170, 174, 181, 189]),
    'net5': np.array([43, 45, 61, 98, 103, 131, 134, 141, 142, 143, 145, 149, 152, 156, 157, 168, 171, 198]),
    'net6': np.array([111, 116, 119, 135, 148, 151, 158, 161, 165, 173, 176, 178, 180, 182, 185, 187, 188, 190, 191, 192, 193, 199]),
    'net7': np.array([68, 85, 93, 104, 108, 112, 113, 118, 120, 129, 139, 147, 150, 155, 175, 179, 183, 194, 195]),
    'net8': np.array([6, 66, 79, 99, 101, 109, 114, 115, 125, 127, 137, 138, 144, 166, 169, 172, 184, 186, 196, 197])
}

NETWORK_NAMES = ['net0', 'net1', 'net2', 'net3', 
                 'net4', 'net5', 'net6', 'net7', 'net8']


def get_reorder_indices(num_rois=200):
    """
    Get reorder indices sorted by network.

    Returns:
        reorder_indices: reordered indices
        network_bounds: boundary positions of each network
    """
    nets = [NET_DEFINITIONS[f'net{i}'] for i in range(9)]

    # Arrange all ROIs in network order
    reorder_indices = np.concatenate(nets)

    # Compute the boundary of each network
    network_bounds = []
    cumsum = 0
    for net in nets:
        cumsum += len(net)
        network_bounds.append(cumsum)

    return reorder_indices, network_bounds


def reorder_matrix(matrix, reorder_indices):
    """
    Reorder a matrix by network order.

    Args:
        matrix: [200, 200] or [1, 1, 200, 200] matrix
        reorder_indices: reorder indices

    Returns:
        reordered_matrix: reordered matrix [200, 200]
    """
    # Convert to numpy array
    if torch.is_tensor(matrix):
        matrix = matrix.detach().cpu().numpy()

    # Handle dimensions
    if matrix.ndim == 4:
        matrix = matrix[0, 0]  # [1, 1, 200, 200] -> [200, 200]
    elif matrix.ndim == 3:
        matrix = matrix[0]  # [1, 200, 200] -> [200, 200]

    # Reorder rows and columns
    reordered = matrix[reorder_indices, :][:, reorder_indices]

    return reordered


def visualize_network_matrix(matrix, save_path='network_matrix.png', title='Brain Network Matrix', 
                             figsize=(12, 10), cmap='RdBu_r', vmin=None, vmax=None, 
                             show_colorbar=True, show_grid=True):
    """
    Visualize the network-sorted brain connectivity matrix.

    Args:
        matrix: [200, 200] or [1, 1, 200, 200] tensor or array
        save_path: save path
        title: chart title
        figsize: figure size
        cmap: colormap
        vmin: minimum value
        vmax: maximum value
        show_colorbar: whether to show the colorbar
        show_grid: whether to show grid lines
    """
    # Get reorder indices
    reorder_indices, network_bounds = get_reorder_indices()

    # Reorder matrix
    reordered_matrix = reorder_matrix(matrix, reorder_indices)

    # Create figure
    fig, ax = plt.subplots(figsize=figsize)

    # Draw heatmap
    im = ax.imshow(reordered_matrix, cmap=cmap, aspect='auto', vmin=vmin, vmax=vmax)

    # Add colorbar
    if show_colorbar:
        cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label('Connection Strength', fontsize=12)

    # Add network boundary lines
    if show_grid:
        for bound in network_bounds[:-1]:
            ax.axhline(y=bound-0.5, color='white', linewidth=2, linestyle='-')
            ax.axvline(x=bound-0.5, color='white', linewidth=2, linestyle='-')

    # Set network labels
    tick_positions = []
    prev_bound = 0
    for bound in network_bounds:
        tick_positions.append((prev_bound + bound) / 2)
        prev_bound = bound

    ax.set_xticks(tick_positions)
    ax.set_yticks(tick_positions)
    ax.set_xticklabels(NETWORK_NAMES, rotation=45, ha='right', fontsize=10)
    ax.set_yticklabels(NETWORK_NAMES, fontsize=10)

    # Set title and labels
    ax.set_title(title, fontsize=14, fontweight='bold', pad=20)
    ax.set_xlabel('Brain Networks', fontsize=12)
    ax.set_ylabel('Brain Networks', fontsize=12)

    # Adjust layout
    plt.tight_layout()

    # Save figure
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Figure saved to: {save_path}")

    # Show figure
    plt.show()

    return fig, ax

def analyze_network_connections(matrix):
    """
    Analyze intra- and inter-network connection statistics.

    Args:
        matrix: [200, 200] or [1, 1, 200, 200] tensor or array

    Returns:
        stats: statistics dictionary
    """
    # Convert to numpy array
    if torch.is_tensor(matrix):
        matrix = matrix.detach().cpu().numpy()

    if matrix.ndim == 4:
        matrix = matrix[0, 0]
    elif matrix.ndim == 3:
        matrix = matrix[0]

    nets = [NET_DEFINITIONS[f'net{i}'] for i in range(9)]

    stats = {
        'intra_network': {},  # intra-network connections
        'inter_network': {}   # inter-network connections
    }

    # Compute connection strength within each network
    for i, net_name in enumerate(NETWORK_NAMES):
        net_indices = nets[i]
        intra_matrix = matrix[np.ix_(net_indices, net_indices)]

        # Exclude the diagonal
        mask = ~np.eye(len(net_indices), dtype=bool)
        intra_values = intra_matrix[mask]

        stats['intra_network'][net_name] = {
            'mean': float(np.mean(intra_values)),
            'std': float(np.std(intra_values)),
            'max': float(np.max(intra_values)),
            'min': float(np.min(intra_values)),
            'num_connections': len(intra_values)
        }

    # Compute inter-network connections
    for i in range(len(NETWORK_NAMES)):
        for j in range(i+1, len(NETWORK_NAMES)):
            net_i_indices = nets[i]
            net_j_indices = nets[j]

            inter_matrix = matrix[np.ix_(net_i_indices, net_j_indices)]
            inter_values = inter_matrix.flatten()

            pair_name = f"{NETWORK_NAMES[i]} <-> {NETWORK_NAMES[j]}"
            stats['inter_network'][pair_name] = {
                'mean': float(np.mean(inter_values)),
                'std': float(np.std(inter_values)),
                'max': float(np.max(inter_values)),
                'min': float(np.min(inter_values)),
                'num_connections': len(inter_values)
            }

    print("\n=================== Network Connection Statistics ==========================")
    print("\nIntra-network connection statistics:")
    for net_name, net_stats in stats['intra_network'].items():
        print(f"{net_name}: mean={net_stats['mean']:.4f}, std={net_stats['std']:.4f}")

    print("\nInter-network connection statistics (top 5):")
    for idx, (pair_name, pair_stats) in enumerate(list(stats['inter_network'].items())[:5]):
        print(f"{pair_name}: mean={pair_stats['mean']:.4f}, std={pair_stats['std']:.4f}")

    return stats




def calculate_cv_metrics(result_all_fold):
    """
    Compute mean and std across five-fold cross-validation.

    Parameters:
    -----------
    result_all_fold : list of dict
        List of per-fold results; each element is a dict of metrics.

    Returns:
    --------
    dict : mean and std for each metric
    """

    # Extract all metric names (use keys of the first fold)
    metric_names = list(result_all_fold[0].keys())

    # Initialize storage arrays
    metrics_arrays = {name: [] for name in metric_names}

    # Collect data from all folds
    for fold_result in result_all_fold:
        for metric in metric_names:
            metrics_arrays[metric].append(fold_result[metric])

    # Convert to numpy arrays
    for metric in metric_names:
        metrics_arrays[metric] = np.array(metrics_arrays[metric])

    # Compute mean and std
    results_summary = {}
    for metric in metric_names:
        mean_val = np.mean(metrics_arrays[metric])
        std_val = np.std(metrics_arrays[metric])
        results_summary[metric] = {
            'mean': mean_val,
            'std': std_val,
            'values': metrics_arrays[metric].tolist()  # keep raw values
        }

    return results_summary

def print_cv_results(results_summary, decimal_places=3):
    """
    Print cross-validation results in a readable format.

    Parameters:
    -----------
    results_summary : dict
        Mean and std for each metric
    decimal_places : int
        Number of decimal places to keep
    """

    print("=" * 60)
    print("Five-fold cross-validation results (mean +/- std)")
    print("=" * 60)

    # Define print format
    format_str = f"{{:<10}} {{:<{15+decimal_places*2}}} {{}}"

    print(f"{'Metric':<10} {'Mean +/- Std':<25} {'Per-fold values'}")
    print("-" * 60)

    for metric, data in results_summary.items():
        # Format mean and std
        mean_str = f"{data['mean']:.{decimal_places}f}"
        std_str = f"{data['std']:.{decimal_places}f}"
        mean_std = f"{mean_str}+/-{std_str}"

        # Format per-fold values
        fold_values = [f"{v:.{decimal_places}f}" for v in data['values']]
        fold_str = "[" + ", ".join(fold_values) + "]"

        print(f"{metric:<10} {mean_std:<25} {fold_str}")

    print("=" * 60)
      
def get_sen_spe(pred_all_fold,label_all_fold):
    
    pred_all_fold=torch.tensor(pred_all_fold)
    label_all_fold=torch.tensor(label_all_fold)
    predicted_classes = (pred_all_fold > 0.5).long()
    TP = (predicted_classes[label_all_fold == 1] == 1).sum().item()
    FN = (predicted_classes[label_all_fold == 1] == 0).sum().item()
    sensitivity= TP / (TP + FN) if (TP + FN) > 0 else 0
    TN = (predicted_classes[label_all_fold == 0] == 0).sum().item()
    FP = (predicted_classes[label_all_fold == 0] == 1).sum().item()
    specificity= TN / (TN + FP) if (TN + FP) > 0 else 0

    return round(sensitivity,4),round(specificity,4)

def save_results(data_name,leixing,fin_pre,fin_rea,fin_id,A1,A2):
    
    path=f'./all_subject/{data_name}/{leixing}/'
    if not os.path.exists(path):
        os.makedirs(path)
        
        
    now = datetime.now()
    print(f'------------------------------Time:{now}------------------------------------------')
    time_now = now.strftime("%Y%m%d_%H%M%S")
    x = pd.Series(fin_pre)
    print(x)
    x.to_excel(f'{path}pre_{time_now}.xlsx',sheet_name='pre')
    y = pd.Series(fin_rea)
    print(y)
    y.to_excel(f'{path}real_{time_now}.xlsx',sheet_name='rea')
    yy=pd.Series(fin_id)
    yy.to_excel(f'{path}id_{time_now}.xlsx',sheet_name='id')
    
    path_A=f'./saved_Encoder_A/{data_name}'
    if not os.path.exists(path_A):
        os.makedirs(path_A)
    path_A1 = os.path.join(path_A, 'A1.npy')
    np.save(path_A1, A1)
    path_A2 = os.path.join(path_A, 'A2.npy')
    np.save(path_A2, A2)
    
    
    print(f'-----------All three files saved----------------')
        
       