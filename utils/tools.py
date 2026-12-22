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
    U_k = U[:, :k]       # [200, 16]
    s_k = s[:k]          # [16]
    Vh_k = Vh[:k, :]     # [16, 200]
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
        self.temperature = temperature  
        self.a=a
        self.b=b
        self.task=task

    def forward(self,y1,y2, z1, z2,Y):
        
        if z2 is not None:
            batch_size = z1.size(0)

            # Normalize feature vectors (important)
            z1 = F.normalize(z1, dim=1)  
            z2 = F.normalize(z2, dim=1)  

            # Compute similarity matrix (cosine similarity)
            sim_matrix = torch.mm(z1, z2.T) / self.temperature  

            # Build positive/negative labels
            labels = torch.arange(batch_size).to(z1.device)  # [0, 1, 2, ..., 31]

            # Symmetric loss 
            loss_i = F.cross_entropy(sim_matrix, labels)     
            loss_j = F.cross_entropy(sim_matrix.T, labels)    
            loss = (loss_i + loss_j) / 2                      
        else:
            loss=0

        prediction = y1 if y2 is None else (y1 + y2) / 2
        if self.task == "r":
            loss_task = F.mse_loss(prediction, Y, reduction="mean")
        else:
            loss_task = F.binary_cross_entropy(prediction, Y, reduction="mean")
        return loss + loss_task, loss, loss_task

import numpy as np
import torch
import random


def crop_layout(total_length, crop_ratio, patch_length):
    """Return the number of observed time points and patches for one branch."""
    if total_length < 1 or patch_length < 1 or not 0 < crop_ratio <= 1:
        raise ValueError("Expected a nonempty series, a positive patch length and a crop ratio in (0, 1].")
    length = max(1, round(total_length * crop_ratio))
    return length, (length + patch_length - 1) // patch_length


def pad_temporal_crop(crop, target_length):
    padding = target_length - crop.shape[1]
    if padding:
        last_point = crop[:, -1:, :].expand(-1, padding, -1)
        crop = torch.cat((crop, last_point), dim=1)
    return crop


def build_two_branch_inputs(X, crop_ratio1, crop_ratio2, seg_len1, seg_len2):
    num_subjects, total_length, num_rois = X.shape
    length1, patches1 = crop_layout(total_length, crop_ratio1, seg_len1)
    length2, patches2 = crop_layout(total_length, crop_ratio2, seg_len2)
    if length2 == total_length:
        raise ValueError("The two temporal crops must have different start points.")

    first = pad_temporal_crop(X[:, :length1, :], patches1 * seg_len1)
    second = pad_temporal_crop(X[:, -length2:, :], patches2 * seg_len2)
    return first, second.reshape(num_subjects, patches2, seg_len2, num_rois)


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

    print("saving...")
    batch_num = len(A_list)
    for i in range(batch_num):  # batch
        att_maps = A_list[i].detach().cpu().numpy()  # [roi*seg_num, head, roi, roi]
        seg_num, head, row, col = att_maps.shape

        filepath = os.path.join(path, "batch_" + str(i + 1))
        if not os.path.exists(filepath):
            os.makedirs(filepath)

        for h in range(head):  
            attention_map = att_maps[0, h, :, :]  # roi, roi

            for s in range(1, seg_num):  # seg_num
                attention_map += att_maps[s, h, :, :]
                print(attention_map.shape)
            attention_map = attention_map / seg_num
            filename = "head_" + str(h + 1) + ".npy"
            np.save(os.path.join(filepath, filename), attention_map)


def batch_att_save(roi, A_list, path):
    print("saving...")
    batch_num = len(A_list)
    for i in range(batch_num):  # batch
        att_maps = torch.stack(A_list[i]).detach().cpu().numpy()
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

    return X_data, Y_data,ID_data


def avg_std(Y_data):
    """
    Compute mean and standard deviation.
    """

    avg = np.mean(Y_data)
    std = np.std(Y_data)

    return avg, std

def write_row(sheet, row_ind, data_list):
    
    row = sheet.row(row_ind)
    for col_ind, col_value in enumerate(data_list):
        row.write(col_ind, col_value)
    return

def write_table_to_sheet(table, work_book, sheet_name=None):
    
    sheet = work_book.add_sheet(sheet_name)

    for row_ind, row_list in enumerate(table):
        write_row(sheet, row_ind, row_list)

    return work_book

def export_record(filepath, values):
   
    read_book = xlrd.open_workbook(filepath, formatting_info=True)
    read_sheet = read_book.sheet_by_index(0)
    last_row = read_sheet.nrows

    work_book = copy(read_book)
    sheet = work_book.get_sheet(0)
    write_row(sheet, last_row, values)
    work_book.save(filepath)

def register_record(filepath, timestamp, dataset_name, setting, best_metrics):
   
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
    
    nets = [NET_DEFINITIONS[f'net{i}'] for i in range(9)]

    
    reorder_indices = np.concatenate(nets)

    network_bounds = []
    cumsum = 0
    for net in nets:
        cumsum += len(net)
        network_bounds.append(cumsum)

    return reorder_indices, network_bounds


def reorder_matrix(matrix, reorder_indices):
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
    
    if torch.is_tensor(matrix):
        matrix = matrix.detach().cpu().numpy()

    if matrix.ndim == 4:
        matrix = matrix[0, 0]
    elif matrix.ndim == 3:
        matrix = matrix[0]

    nets = [NET_DEFINITIONS[f'net{i}'] for i in range(9)]

    stats = {
        'intra_network': {},  
        'inter_network': {}   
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
        
       