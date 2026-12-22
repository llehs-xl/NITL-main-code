from data.data_loader import Dataset_fMRI
from cube_exp.exp_basic import Exp_Basic
from models.NITL import NITL

from models.NITLSingle import NITLSingle

from utils.tools import EarlyStopping, adjust_learning_rate, build_two_branch_inputs
from utils.tools import NCELoss
from utils.metrics import metric

import numpy as np

import torch
import torch.nn as nn
from torch import optim
from torch.utils.data import DataLoader
from torch.nn import DataParallel

from thop import profile

import scipy.io as sio

import os
import time
import json
import pickle
import warnings


import pandas as pd
import sklearn
from sklearn.metrics import r2_score
from sklearn.metrics import mean_squared_error
from sklearn.metrics import mean_absolute_error
from math import sqrt
from utils.tools import *

warnings.filterwarnings('ignore')

class Exp_cubeformer(Exp_Basic):
    def __init__(self, args, train_X, train_y,train_id_need, train_ID, vali_X, vali_y, vali_id_need,vali_ID, test_X, test_y,test_id_need, test_ID,group_FC_SVD,group_FC_SVD2):
        super(Exp_cubeformer, self).__init__(args)
        
        if group_FC_SVD is not None:
            self.group_FC_SVD=group_FC_SVD.to(self.device)
        else:
            self.group_FC_SVD=None
        if self.args.use_patch2 is True and group_FC_SVD2 is not None:
            self.group_FC_SVD2=group_FC_SVD2.to(self.device)
        else:
            self.group_FC_SVD2=None
    
        self.train_X = train_X.to(self.device)
        self.train_y = train_y.to(self.device)
        self.train_id_need=train_id_need.to(self.device)
        self.train_ID = train_ID.to(self.device)

        self.vali_X = vali_X.to(self.device)
        self.vali_y = vali_y.to(self.device)
        self.vali_id_need=vali_id_need.to(self.device)
        self.vali_ID = vali_ID.to(self.device)

        self.test_X = test_X.to(self.device)
        self.test_y = test_y.to(self.device)
        self.test_id_need=test_id_need.to(self.device)
        self.test_ID = test_ID.to(self.device)
        
        
        print(" Generate hard prompt for each dataset ")
        self._get_domain()

    def _build_model(self):
        
        if self.args.use_patch2 is True:
            print(f"================================Building model!! ===============================")
            model = NITL(
            self.args.task,
            self.args.data_dim,
            self.args.in_len,
            self.args.seg_len,
            self.args.seg_len2,
            self.args.patch_num2,
            self.args.d_model,
            self.args.d_instance,
            self.args.use_encoder,
            self.args.d_ff,
            self.args.n_heads,
            self.args.dropout,
            self.args.use_llm,
            self.args.use_finetune,
            self.args.use_group_FC,
            self.args.llm_model,
            self.args.llm_layers,
            self.args.use_hard_prompt,
            self.args.use_soft_prompt,
            self.args.use_sparse_hard,
            self.args.num_rand_blocks,
            self.args.global_net,
            self.args.use_global,
            self.args.use_random,
            self.args.use_inter_network_l1,
            self.args.l1_lambda,
            self.device
        ).float()
            
        else:
            
            model = NITLSingle(
            self.args.task,
            self.args.data_dim,
            self.args.in_len,
            self.args.seg_len,
            self.args.d_model,
            self.args.d_instance,
            self.args.use_encoder,
            self.args.d_ff,
            self.args.n_heads,
            self.args.dropout,
            self.args.use_llm,
            self.args.use_finetune,
            self.args.use_group_FC,
            self.args.llm_model,
            self.args.llm_layers,
            self.args.use_hard_prompt,
            self.args.use_soft_prompt,
            self.args.use_sparse_hard,
            self.args.num_rand_blocks,
            self.args.global_net,
            self.args.use_global ,
            self.args.use_random,
            self.args.use_inter_network_l1,
            self.args.l1_lambda,
            self.device
        ).float()
            

        if self.args.use_multi_gpu and self.args.use_gpu:
            model = nn.DataParallel(model, device_ids=self.args.device_ids)

        print(f'Trainable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}')
        return model

    def _get_data(self, flag):
        args = self.args
        if flag == 'test':
            shuffle_flag = False
            drop_last = False
            batch_size = args.batch_size
            X_data = self.test_X
            Y_data = self.test_y
            ID_Data = self.test_id_need
            subject_ID = self.test_ID
        elif flag == 'val':
            shuffle_flag = False
            drop_last = False
            batch_size = args.batch_size
            X_data = self.vali_X
            Y_data = self.vali_y
            ID_Data = self.vali_id_need
            subject_ID = self.vali_ID
        else:
            shuffle_flag = True
            drop_last = False
            batch_size = args.batch_size
            X_data = self.train_X
            Y_data = self.train_y
            ID_Data = self.train_id_need
            subject_ID = self.train_ID

        X_data_patch = None
        if args.use_patch2 is True:
            X_data, X_data_patch = build_two_branch_inputs(
                X_data, args.crop_ratio1, args.crop_ratio2, args.seg_len, args.seg_len2
            )

        data_set = Dataset_fMRI(
            X_data,
            Y_data,
            ID_Data,
            X_data_patch,
            subject_ID
        )
        print(flag, len(data_set))
        
        data_loader = DataLoader(
            data_set,
            batch_size=batch_size,
            shuffle=shuffle_flag,
            num_workers=args.num_workers,
            drop_last=drop_last)
        print(f' In _get_data, X_data_patch is None: {X_data_patch is None} ')
        return data_set, data_loader

    def _get_domain(self):

        domain_knowledges = {
            "adhd": "Typically, ADHD is more common in males than females, with a male-to-female "
                    "ratio in children ranging from 2:1 to 4:1. In adults, this gender difference "
                    "becomes less pronounced, although there are still slightly more male patients.",
                    "Research indicates that the prevalence of ADHD in childhood is approximately 5%-7%. "
                    "As children grow older, some may experience a reduction or change in symptoms, "
                    "but about 60%-80% of children continue to exhibit ADHD symptoms during adolescence. "
                    "In adulthood, the number of ADHD patients is relatively lower, with an estimated "
                    "prevalence of 2%-5% among adults."
            "adni": "",
            "abide2": "",
            "cobre": "",
            "camcan":"" ,
            "nki": ""
        }
        self.domain_knowledge = domain_knowledges[self.args.dataset_name.split("-")[0]]

        dataset_descriptions = {
            "adhd": "fMRI (functional magnetic resonance imaging) time series refers"
                    " to the continuous data of brain activity recorded during an fMRI scan, "
                    "where each time point includes the brain activity of all brain regions "
                    "at a specific moment."
                    "The ADHD dataset includes fMRI time series from 517 subjects, "
                    "both healthy and diagnosed, collected from different sites. "
                    "Each subject's data consists of 200 brain regions, with 150 time points per region.",
            "adni": "",
            "abide2": "",
            "cobre": "",
            "camcan": "The Cam-CAN dataset is a fMRI dataset collected and published by the Cambridge"
                      " Centre for Ageing and Neuroscience (Cam-CAN) at the University of Cambridge, UK. "
                      "It has gained significant attention in the field of fMRI-based individual cognitive "
                      "parameter prediction. The Cam-CAN dataset used in thi study primarily focuses on brain "
                      "aging research and includes resting-state data and demographic information from "
                      "approximately 700 healthy adult participants, ranging in age from 18 to 88 years. "
                      "The dataset is structured into 10-year age groups, with around 100 samples per age "
                      "group. After preprocessing, the dataset now contains approximately 600 participants "
                      "with time series data from 200 brain regions. Each region's time series consists of "
                      "256 time points.",
            "nki": "The NKI-RS dataset is collected and released by the Nathan Kline Institute-Rockland Sample "
                   "(NKI-RS) project. It includes resting-state fMRI data and demographic information from over 1,000"
                   " individuals, along with extensive physiological and psychological assessments, as well as genetic "
                   "information, covering a wide age range. After preprocessing, the dataset contains time series data from "
                   "264 brain regions for over 1,000 participants, with each brain region's time series consisting "
                   "of 115 time points."
        }
        self.dataset_description = dataset_descriptions[self.args.dataset_name.split("-")[0]]

        task_descriptions = {"adhd": "Based on the given fMRI time series, perform a ADHD disorder classification"
                                     " task where the label for patients with the condition is 1, and the "
                                     "label for those without the condition is 0.",
                             "adni": "",
                             "abide2": "",
                             "cobre": "",
                             "camcan-age": "Based on the given fMRI time series, a regression task is performed "
                                            "to predict the age of each subject.",
                             "camcan-iq": "Based on the given fMRI time series, a regression task is performed "
                                            "to predict the IQ of each subject.",
                             "camcan-gender": "Based on the given fMRI time series, gender classification is "
                                              "performed, where the label for males is 0 and the label for "
                                              "females is 1.",
                             "nki-age": "Based on the given fMRI time series, a regression task is performed "
                                        "to predict the age of each subject.",
                             "nki-gender": "Based on the given fMRI time series, gender classification is "
                                            "performed, where the label for males is 0 and the label for "
                                            "females is 1."
                             }
        self.task_description = task_descriptions[self.args.dataset_name]

    def _get_subject_statistic(self, batch_id):

        sexs = []
        ages = []

        self.mat_data = sio.loadmat(
            os.path.join("/DATA/xiaoxi/Data/TS/Disorder_200/", self.args.dataset_name.upper() + '_ts_label.mat'))

        all_subject_id = self.mat_data['name'].reshape(-1)
        if all_subject_id[0].startswith("sub-"):
            for i in range(all_subject_id.shape[0]):
                all_subject_id[i] = all_subject_id[i].replace("sub-", "")
        num = len(all_subject_id)

        for id in batch_id:
            for row in range(num):
                if all_subject_id[row].astype(int) == int(id.cpu()):
                    sex = self.mat_data['sex'].reshape(-1)[row]
                    if sex == 1:
                        sex = "male"
                    else:
                        sex = "female"
                    sexs.append(sex)

                    age = self.mat_data['age'].reshape(-1)[row]
                    age = str(age)
                    ages.append(age)
                    break

        return sexs, ages

    def _get_hard_prompt(self, batch_id):
        hard_prompt = []

        if self.args.use_hard_prompt is True:

            if self.args.dataset_name in ["abide2", "cobre", "adhd"]:
                sexs, ages = self._get_subject_statistic(batch_id)

                for b in range(len(batch_id)):
                    prompt_ = (
                        f"<|start_prompt|>"
                        f"Dataset description: {self.dataset_description}"
                        f"Domain knowledge: {self.domain_knowledge}"
                        f"Task description: {self.task_description}"
                        f"Subject statistics: Here is the information about the subject: "
                        f"The subject is {sexs[b]}, and {ages[b]} years old."
                        "<|end_prompt|>"
                    )
                    hard_prompt.append(prompt_)
            else:
                for b in range(len(batch_id)):
                    prompt_ = (
                        f"<|start_prompt|>"
                        f"Dataset description: {self.dataset_description}"
                        f"Task description: {self.task_description}"
                        "<|end_prompt|>"
                    )
                    hard_prompt.append(prompt_)

        return hard_prompt

    def _process_one_batch(self, batch_x, batch_x_patch, batch_y,batch_id_need, batch_id):
        batch_x = batch_x.float().to(self.device)

        batch_x_patch = batch_x_patch.float().to(self.device)     
        batch_y = batch_y.float().to(self.device)
        batch_hard_prompt = self._get_hard_prompt(batch_id)

        outputs, outputs2, f1, f2, batch_A_1, batch_A_2, inter_l1_1, inter_l1_2 = self.model(batch_x, batch_x_patch, batch_hard_prompt, self.group_FC_SVD, self.group_FC_SVD2)

        return outputs, outputs2, f1, f2, batch_y,batch_id_need, batch_A_1, batch_A_2, inter_l1_1, inter_l1_2

    def _select_optimizer(self):
        model_optim = optim.Adam(self.model.parameters(), lr=self.args.learning_rate)
        return model_optim

    def _select_criterion(self):
        if self.args.task == "r":
            criterion = NCELoss(a=0.5, b=0.5,temperature=0.1,task="r")
        else:
            criterion = NCELoss(a=0.5, b=0.5,temperature=0.1,task="c")

        return criterion

    def vali(self, vali_data, vali_loader, criterion):
        self.model.eval()

        num = 0
        total_loss = 0
        true_list = []
        pred_list = []
        with torch.no_grad():
            for i, (batch_x, batch_x_patch, batch_y, batch_id_need,batch_id) in enumerate(vali_loader):
                
                pred, pred2, f1, f2, true,_, _, _, inter_l1_1, inter_l1_2 = self._process_one_batch(batch_x, batch_x_patch, batch_y, batch_id_need,batch_id)

                for i in range(pred.shape[0]):
                    true_list.append(true[i].item())
                    if self.args.use_patch2 is True:
                        temp=(pred[i].item()+pred2[i].item())/2
                    else:
                        temp=pred[i].item()
                    pred_list.append(temp)

                num += pred.shape[0]
                loss, loss_nce, loss_task = criterion(pred, pred2, f1, f2, true)
                
                if self.model.use_inter_network_l1 is True:
                    l1_loss = 0
                    if inter_l1_1 is not None:
                        l1_loss += inter_l1_1
                    if inter_l1_2 is not None:
                        l1_loss += inter_l1_2
                        l1_loss=l1_loss/2
                    loss = loss + self.model.l1_lambda * l1_loss
                
                total_loss += loss.item()

        mean_loss = total_loss / num

        true_list = np.array(true_list)
        pred_list = np.array(pred_list)
        mse, mae, cor, acc, auc, spe, sen = metric(self.args.task, true_list, pred_list)

        if self.args.task == "r":
            print("         Val mse:{0:.4f}, mae:{1:.4f}, cor:{2:.4f}".format(mse, mae, cor))
        else:
            print(
                "         Val loss:{0:.3f}, acc:{1:.3f}, auc:{2:.3f}, spe:{3:.3f}, sen:{4:.3f}".
                format(mean_loss, acc, auc, spe, sen))

        self.model.train()

        return mean_loss

    def train(self, setting):
        train_data, train_loader = self._get_data(flag='train')
        vali_data, vali_loader = self._get_data(flag='val')

        path = os.path.join(self.args.checkpoints, setting)
        if not os.path.exists(path):
            os.makedirs(path)
        with open(os.path.join(path, "args.json"), 'w') as f:
            json.dump(vars(self.args), f, indent=True)

        early_stopping = EarlyStopping(patience=self.args.patience, verbose=True)

        model_optim = self._select_optimizer()
        criterion = self._select_criterion()
        
        for epoch in range(self.args.train_epochs):
            iter_count = 0

            num = 0
            train_loss = 0
            true_list = []
            pred_list = []
            loss_nce_avg=0
            loss_task_avg=0
            loss_L1_avg=0

            self.model.train()
            epoch_time = time.time()

            for i, (batch_x, batch_x_patch, batch_y,batch_id_need,batch_id) in enumerate(train_loader):
                iter_count += 1

                model_optim.zero_grad()
                pred, pred2, f1, f2, true,_, _, _, inter_l1_1, inter_l1_2 = self._process_one_batch(batch_x, batch_x_patch, batch_y, batch_id_need,batch_id)
                num += pred.shape[0]
                for i in range(pred.shape[0]):
                    true_list.append(true[i].item())
                    if self.args.use_patch2 is True:
                        temp=(pred[i].item()+pred2[i].item())/2
                    else:
                        temp=pred[i].item()
                    pred_list.append(temp)

                loss, loss_nce, loss_task = criterion(pred, pred2, f1, f2, true)
                
                if self.model.use_inter_network_l1 is True:
                    l1_loss = 0
                    if inter_l1_1 is not None:
                        l1_loss += inter_l1_1
                    if inter_l1_2 is not None:
                        l1_loss += inter_l1_2
                        l1_loss=l1_loss/2
                    loss = loss + self.model.l1_lambda * l1_loss
                    loss_L1_avg+=l1_loss.item()
                
                train_loss += loss.item()
                loss = loss.to(self.device)
               
                if self.args.use_patch2 is True:
                    loss_nce_avg+=loss_nce.item()
                else:
                    loss_nce_avg+=0
                    
                loss_task_avg+=loss_task.item()

                loss.backward()
                model_optim.step()

            print("Epoch: {} cost time: {:.4f}".format(epoch + 1, time.time() - epoch_time))

            true_list = np.array(true_list)
            pred_list = np.array(pred_list)

            mse, mae, cor, acc, auc, spe, sen = metric(self.args.task, true_list, pred_list)

            print("         Train Total Loss: {:.4f} loss_nce_avg: {:.4f} loss_task_avg:{:.4f} loss_L1_avg:{:.4f} ".format((train_loss / num),(loss_nce_avg/num),(loss_task_avg/num),(loss_L1_avg/num)))
            if self.args.task == "r":
                print("         Train mse:{0:.4f}, mae:{1:.4f}, cor:{2:.4f}".format(mse, mae, cor))
            else:
                print(
                    "         Train acc:{:.3f}, auc:{:.3f}, spe:{:.3f}, sen:{:.3f}".
                    format(acc, auc, spe, sen))
            
            
            if (epoch + 1) % 1 == 0:
                vali_loss = self.vali(vali_data, vali_loader, criterion)

                early_stopping(vali_loss, self.model, path)
                if early_stopping.early_stop:
                    print("Early stopping")
                    break

            adjust_learning_rate(model_optim, epoch + 1, self.args)
        
        print(f'!!!!!!!!!!!!All epochs training finished!!!!!!!!!!!! ')
        best_model_path = path + '/' + 'checkpoint.pth'
        self.model.load_state_dict(torch.load(best_model_path))
        state_dict = self.model.module.state_dict() if isinstance(self.model, DataParallel) else self.model.state_dict()
        torch.save(state_dict, path + '/' + 'checkpoint.pth')


    def test(self, setting):
        test_data, test_loader = self._get_data(flag='test')

        self.model.eval()
        path = os.path.join(self.args.checkpoints, setting)
        self.model.load_state_dict(torch.load(path + '/' + 'checkpoint.pth'))

        trues = []
        preds = []
        A1_list=[]
        A2_list=[]
        true_list = []
        pred_list = []
        id_list=[]

        with torch.no_grad():
            for i, (batch_x, batch_x_patch, batch_y, batch_id_need,batch_id) in enumerate(test_loader):
                
                pred, pred2, f1, f2, true,id_there, batch_test_A1, batch_test_A2, _, _ = self._process_one_batch(batch_x, batch_x_patch, batch_y,batch_id_need, batch_id)
                print(f'Testing batch {i} batch_test_A1={batch_test_A1.shape} batch_test_A2={batch_test_A2.shape} ')
                
                A1_list.extend(batch_test_A1.cpu().numpy())
                A2_list.extend(batch_test_A2.cpu().numpy())
                

                true_list.extend(true.cpu().numpy())
                id_list.extend(id_there.cpu().numpy())
                
                if self.args.use_patch2 is True:
                    aa=(pred+pred2)/2
                else:
                    aa=pred
                pred_list.extend(aa.cpu().numpy())

        pred_list=np.array(pred_list)
        true_list=np.array(true_list)
        
        print(f'Test results pred_list={pred_list.shape}  true_list={true_list.shape} ')
        
        mse, mae, cor, acc, auc, spe, sen = metric(self.args.task, true_list, pred_list)
        
        
        
        metrics_dict_final={}
        if self.args.task == "r":
            pr2=pd.Series(pred_list,dtype=np.float64)
            re2=pd.Series(true_list,dtype=np.float64)
            metrics_dict_final= {}
            metrics_dict_final['r'] =round(pr2.corr(re2), 4)
            metrics_dict_final['mae'] = round(mean_absolute_error(re2,pr2),4)
            metrics_dict_final['r2'] = round(r2_score(re2, pr2),4)
            metrics_dict_final['mse']=round(mean_squared_error(re2,pr2),4)
            metrics_dict_final['rmse']=round(sqrt(metrics_dict_final['mse']),4)
            print('mse:{:.4f}, mae:{:.4f}, cor:{:.4f}'.format(mse, mae, cor))
            print(f'metrics_dict_final={metrics_dict_final}')
        else:
            rea_age_dist=true_list
            pre_age_dist_prob=pred_list.copy()
            pre_age_dist=np.where(pred_list > 0.5, 1, 0)
            
            metrics_dict_final= {}
            metrics_dict_final['Accuracy'] = round(sklearn.metrics.accuracy_score(rea_age_dist, pre_age_dist),4)
            metrics_dict_final['Precision'] = round(sklearn.metrics.precision_score(rea_age_dist, pre_age_dist),4)
            metrics_dict_final['Recall'] = round(sklearn.metrics.recall_score(rea_age_dist, pre_age_dist),4)
            metrics_dict_final['F1'] = round(sklearn.metrics.f1_score(rea_age_dist, pre_age_dist),4)
            metrics_dict_final['AUROC'] = round(sklearn.metrics.roc_auc_score(rea_age_dist, pre_age_dist_prob),4)
            metrics_dict_final['AUPRC'] = round(sklearn.metrics.average_precision_score(rea_age_dist, pre_age_dist_prob),4)
            metrics_dict_final['SEN'],metrics_dict_final['SPE'] =get_sen_spe(pre_age_dist,rea_age_dist)
            print('acc:{:.4f}, auc:{:.4f}, spe:{:.3f}, sen:{:.3f},'.format(acc, auc, spe, sen))
            print(f'metrics_dict_final={metrics_dict_final}')

        del self.model

        return  pred_list, true_list,id_list,A1_list,A2_list,metrics_dict_final
