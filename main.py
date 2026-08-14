import argparse
import os
import shutil
import scipy.io as sio
import numpy as np
import torch
from sklearn.model_selection import KFold, StratifiedKFold
from cube_exp.exp_cubeformer import Exp_cubeformer
from utils.tools import Standard, register_record, avg_std,SVD
import time
import random
from utils.tools import save_results,print_cv_results,calculate_cv_metrics,shuffle,set_random_seed

parser = argparse.ArgumentParser(description='NITL')
parser.add_argument('--task', type=str, required=False, default='c', help='task, r or c') 

parser.add_argument('--dataset_name', type=str, required=False, default='camcan-age', help='dataset_name')
parser.add_argument('--in_len', type=int, default=256, help='input MTS length (T)') 
parser.add_argument('--data_dim', type=int, default=200, help='Number of dimensions of the MTS data (D)') 

parser.add_argument('--seg_len', type=int, default=16, help='segment length (L_seg)')
parser.add_argument('--d_model', type=int, default=256, help='dimension of ts seg') # patch [32,200,17,16] encoded to [32,200,17,d_model] before region transformer
parser.add_argument('--d_instance', type=int, default=768, help='d`, dimension of instance/window, ''must set to same as llama(4096) or other pretrained models(768)')
# After region transformer: [32,200,17,256] -> [32,17,200*256] -> [32,17,d_instance] (LLM dimension)
# ---------------- patch2 (added by xule) ------------------
parser.add_argument('--patch_num2', type=int, default=8, help='number of patch2')
parser.add_argument('--seg_len2', type=int, default=16, help='segment length (L_seg)')
parser.add_argument('--max_overlap_ratio', type=float, default=0.5, help='max_overlap_ratio between patch2 and patch2')
parser.add_argument('--min_overlap_ratio', type=float, default=0.1, help='max_overlap_ratio between patch2 and patch2')
parser.add_argument('--use_group_FC', default=False, help='use roi transformer')
parser.add_argument('--use_patch2', default=True, help='use roi transformer')

# ---------------- embedding ------------------
parser.add_argument('--use_encoder',default=True, help='use roi transformer')
parser.add_argument('--d_ff', type=int, default=512, help='dimension of MLP in transformer')
parser.add_argument('--n_heads', type=int, default=8, help='num of heads')  # 8 heads

# ---------------- llm ----------------
parser.add_argument('--use_llm', default=True, help="use llm")
parser.add_argument('--use_finetune', default=True, help="finetune wp and ln")
parser.add_argument('--llm_model', choices={"GPT2", "BERT", "RoBERTa", "T5"},default="BERT", help="LLM Model")
parser.add_argument('--llm_layers', type=int, default=12,help='Number of transformer encoder layers (blocks)')
parser.add_argument('--use_hard_prompt', default=False, help="use prompt")
parser.add_argument('--use_soft_prompt', default=False, help="use prompt")

# ---------------- train ----------------
parser.add_argument('--num_splits', type=int, default=5, help='kfold validation')
parser.add_argument('--num_workers', type=int, default=0, help='data loader num workers')
parser.add_argument('--train_epochs', type=int, default=100, help='train epochs') 
parser.add_argument('--patience', type=int, default=15, help='early stopping patience') 
parser.add_argument('--learning_rate', type=float, default=1e-5, help='optimizer initial learning rate')
parser.add_argument('--lradj', type=str, default='type3', help='adjust learning rate')
parser.add_argument('--batch_size', type=int, default=32, help='batch size of train input data')
parser.add_argument('--dropout', type=float, default=0, help='dropout') 
parser.add_argument('--seed', type=int, help='dropout') #default=5, 
parser.add_argument('--use_gpu', type=bool, default=True, help='use gpu')
parser.add_argument('--gpu', type=int, default=1, help='gpu') 
parser.add_argument('--use_multi_gpu', action='store_true', help='use multiple gpus', default=False)
parser.add_argument('--devices', type=str, default='0,1,2,3', help='device ids of multile gpus')
parser.add_argument('--checkpoints', type=str, help='location to store model checkpoints')

# ---------------- sparse----------------
parser.add_argument('--use_sparse_hard', default=True, help="use sparse attention")
parser.add_argument('--global_net', type=str, default="net2", help='global network name')
parser.add_argument('--use_global', default=False, help='whether to use global network connections')
parser.add_argument('--use_random',  default=False, help='whether to use random attention')
parser.add_argument('--num_rand_blocks', type=int, default=10, help='number of random blocks for sparse attention')
parser.add_argument('--use_inter_network_l1', default=True, help='whether to use inter-network L1 regularization')
parser.add_argument('--l1_lambda', type=float, default=1, help='L1 regularization coefficient')
parser.add_argument("--leixing", type=str, default="zhu", help="abla or para")

args= parser.parse_args()

root_path = "/data/xule/data/"
ts_file = {"CAMCAN-AGE": "CAMCAN/age_TS.npy", "CAMCAN-IQ": "CAMCAN/IQ_TS.npy",
            "CAMCAN-GENDER": "CAMCAN/sex_TS.npy",
            "NKI-AGE": "NKI/age_TS.npy", "NKI-GENDER": "NKI/sex_TS.npy"}
label_file = {"CAMCAN-AGE": "CAMCAN/age_label.npy", "CAMCAN-IQ": "CAMCAN/IQ_label.npy",
                "CAMCAN-GENDER": "CAMCAN/sex_label.npy",
                "NKI-AGE": "NKI/age_label.npy", "NKI-GENDER": "NKI/sex_label.npy"}
X_data = torch.tensor(np.load(os.path.join(root_path, ts_file[args.dataset_name.upper()])))  # 600,256,200
Y_data = torch.tensor(np.load(os.path.join(root_path, label_file[args.dataset_name.upper()])))
ID_data=np.arange(len(Y_data))
ID_data=torch.tensor(ID_data)
print(f"************** Data loaded:  X_data={X_data.shape}   Y_data={Y_data.shape}   ID_data={ID_data.shape} **************")
# subject ID
subject_ID = torch.arange(0, X_data.shape[0])
    
if args.dataset_name in ["camcan-age", "camcan-iq"]:
    args.task = "r"
    args.in_len=256
    args.data_dim=200
elif args.dataset_name=='camcan-gender':
    args.task = "r"
    args.in_len=256
    args.data_dim=200
    args.task = "c"
elif args.dataset_name=='nki-age':
    args.task = "r"
    args.in_len=115
    args.data_dim=264
elif args.dataset_name=='nki-gender':
    args.task = "c"
    args.in_len=115
    args.data_dim=264
    
set_random_seed(42)
    
X_data, Y_data,ID_data = shuffle(X_data, Y_data, ID_data,seed=seed)
print(f'*******************Task: {args.dataset_name} X_data={X_data.shape} Y_data={Y_data.shape} ID_data={ID_data.shape} llm_model={args.llm_model}*******************')

# -------------------------- time ----------------------------
formatted_time = time.strftime('%Y-%m-%d-%H:%M:%S', time.localtime(time.time()))
print(f"*******************Current time: {formatted_time}*******************")

hp = f"gpu:{args.gpu}_seed:{args.seed}_lr:{args.learning_rate}_dropout:{args.dropout}"
checkpoints = './checkpoints/' + args.dataset_name + '/' + formatted_time + '_' + hp + '/'
args.checkpoints=checkpoints


print('*' * 100)
print(f'\nCurrent config args= {args}')
print('*' * 100)

args.use_gpu = True if torch.cuda.is_available() and args.use_gpu else False
if args.use_gpu and args.use_multi_gpu:
    args.devices = args.devices.replace(' ', '')
    device_ids = args.devices.split(',')
    args.device_ids = [int(id_) for id_ in device_ids]
    args.gpu = args.device_ids[0]
    print(args.gpu)

Exp = Exp_cubeformer

# Metrics across all folds
A1=[]
A2=[]
pred_all_fold,label_all_fold,id_all_fold=[],[],[]
result_all_fold=[]

if args.task == 'r':
    kf = KFold(n_splits=args.num_splits)
    ik = 0  
    
    for train_index, test_index in kf.split(X_data):
        ik += 1
        print('-' * 40, 'fold {}'.format(str(ik)), '-' * 40)
        
        train_X, train_y,train_id_need, train_ID = X_data[train_index], Y_data[train_index], ID_data[train_index],subject_ID[train_index]
        test_X, test_y, test_id_need,test_ID = X_data[test_index], Y_data[test_index],ID_data[test_index],subject_ID[test_index]

        # Validation set
        vali = int(train_X.shape[0] * 0.1)
        vali_X, vali_y, vali_id_need,vali_ID = train_X[:vali, ...], train_y[:vali], train_id_need[:vali],train_ID[:vali]
        train_X, train_y, train_id_need,train_ID = train_X[vali:, ...], train_y[vali:], train_id_need[vali:],train_ID[vali:]
        
        if (args.use_soft_prompt is True):
            group_FC_SVD,group_FC_SVD2=SVD(train_X,args.seg_len,args.seg_len2,args.use_patch2)
        else:
            group_FC_SVD,group_FC_SVD2=None,None
         
        # Standardization
        train_X, vali_X, test_X = Standard(train_X, vali_X, test_X)

        # setting record of experiments
        setting = 'ue{}_ul{}_uh{}_us{}_llm{}_layer{}/fold{}'.format(
            args.use_encoder,
            args.use_llm,
            args.use_hard_prompt,
            args.use_soft_prompt,
            args.llm_model,
            args.llm_layers,
            ik)
        
        # Ensure X_data has shape (600, 256, 200)
        exp = Exp(args, train_X, train_y, train_id_need,train_ID, vali_X, vali_y, vali_id_need,vali_ID, test_X, test_y,test_id_need,test_ID,group_FC_SVD,group_FC_SVD2) 


        print('~' * 20, 'start training', '~' * 20)
        exp.train(setting)

        print('~' * 20, 'start testing', '~' * 20)
        pred_list, true_list,id_list,a1,a2,metrics_dict_final = exp.test(setting) #(120,17,8,200,200)


        result_all_fold.append(metrics_dict_final)
        a1=np.array(a1)
        a2=np.array(a2)
        print(f'Fold {ik}    a1={a1.shape} a2={a2.shape}            ')
        A1.extend(a1)
        A2.extend(a2)
        pred_all_fold.extend(pred_list)
        label_all_fold.extend(true_list)
        id_all_fold.extend(id_list)
        
    label_all_fold=np.array(label_all_fold)
    pred_all_fold=np.array(pred_all_fold)
    id_all_fold=np.array(id_all_fold)
    print(f'------------------------------------{args.dataset_name} 5-fold finished!------------------------------------')
    print("-" * 40, f" {args.num_splits}_fold_average ", "-" * 40)
    print(f' seed={args.seed} patch2={args.use_patch2} LLM={args.use_llm} roi transformer={args.use_encoder} use_sparse_hard={args.use_sparse_hard} layers={args.llm_layers} model={args.llm_model}')
    print(f'A1={len(A1)} A2={len(A2)}')
    
    print_cv_results(calculate_cv_metrics(result_all_fold), decimal_places=3)
    # save_results(args.dataset_name,args.leixing,pred_all_fold,label_all_fold,id_all_fold,A1,A2)
     
    # Run visualization first
    try:
        shutil.rmtree(checkpoints)
        print(f"Folder {checkpoints} deleted successfully")
    except FileNotFoundError:
        print(f"Folder {checkpoints} does not exist")
    except PermissionError:
        print(f"Permission denied, cannot delete {checkpoints}")
    except Exception as e:
        print(f"Error deleting folder: {e}")
    

else:
    kf = StratifiedKFold(n_splits=args.num_splits)
    ik = 0 

    for train_index, test_index in kf.split(X_data, Y_data):
        ik += 1
        print('-' * 40, 'fold {}'.format(str(ik)), '-' * 40)

        train_X, train_y, train_id_need,train_ID = X_data[train_index], Y_data[train_index], ID_data[train_index],subject_ID[train_index]
        test_X, test_y, test_id_need,test_ID = X_data[test_index], Y_data[test_index], ID_data[test_index],subject_ID[test_index]

        # Validation set
        vali = int(train_X.shape[0] * 0.1)
        vali_X, vali_y,vali_id_need,vali_ID = train_X[:vali, ...], train_y[:vali],train_id_need[:vali], train_ID[:vali]
        train_X, train_y,train_id_need, train_ID = train_X[vali:, ...], train_y[vali:],train_id_need[vali:], train_ID[vali:]
        
        if (args.use_soft_prompt is True):
            group_FC_SVD,group_FC_SVD2=SVD(train_X,args.seg_len,args.seg_len2,args.use_patch2)
        else:
            group_FC_SVD,group_FC_SVD2=None,None
            
        
        # Standardization
        train_X, vali_X, test_X = Standard(train_X, vali_X, test_X)

        # setting record of experiments
        setting = 'ue{}_ul{}_uh{}_us{}_llm{}_layer{}/fold{}'.format(
            args.use_encoder,
            args.use_llm,
            args.use_hard_prompt,
            args.use_soft_prompt,
            args.llm_model,
            args.llm_layers,
            ik)
        
        
        exp = Exp(args, train_X, train_y,train_id_need, train_ID, vali_X, vali_y,vali_id_need, vali_ID, test_X, test_y,test_id_need,test_ID,group_FC_SVD,group_FC_SVD2)  # set experiments

        print('~' * 20, 'start training', '~' * 20)
        exp.train(setting)

        print('~' * 20, 'start testing', '~' * 20)
        pred_list, true_list,id_list,a1,a2,metrics_dict_final = exp.test(setting)


        result_all_fold.append(metrics_dict_final)
        a1=np.array(a1)
        a2=np.array(a2)
        print(f'Fold {ik}    a1={a1.shape} a2={a2.shape}            ')
        A1.extend(a1)
        A2.extend(a2)
        pred_all_fold.extend(pred_list)
        label_all_fold.extend(true_list)
        id_all_fold.extend(id_list)
    
    label_all_fold=np.array(label_all_fold)
    pred_all_fold=np.array(pred_all_fold)
    id_all_fold=np.array(id_all_fold)
    print(f'------------------------------------{args.dataset_name} 5-fold finished!------------------------------------')
    print("-" * 40, f" {args.num_splits}_fold_average ", "-" * 40)
    print(f' seed={args.seed} patch2={args.use_patch2} LLM={args.use_llm} roi transformer={args.use_encoder} use_sparse_hard={args.use_sparse_hard}  layers={args.llm_layers} model={args.llm_model} ')
    print(f'A1={len(A1)} A2={len(A2)}')
    print_cv_results(calculate_cv_metrics(result_all_fold), decimal_places=3)
    
    # save_results(args.dataset_name,args.leixing,pred_all_fold,label_all_fold,id_all_fold,A1,A2)
    
    # Run visualization; do not delete for now
    try:
        shutil.rmtree(checkpoints)
        print(f"Folder {checkpoints} deleted successfully")
    except FileNotFoundError:
        print(f"Folder {checkpoints} does not exist")
    except PermissionError:
        print(f"Permission denied, cannot delete {checkpoints}")
    except Exception as e:
        print(f"Error deleting folder: {e}")





