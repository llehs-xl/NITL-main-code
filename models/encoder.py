"""
Encoder modules with ROI attention.
"""
import torch.nn as nn
from einops import rearrange
from models.attn import AttentionLayer
import numpy as np
import torch


class ROIAttentionLayer(nn.Module):
    """
    The Three Stage Attention (TSA) Layer
    input/output shape: [batch_size, Data_dim(D), Seg_num(L), d_model]
    time + roi + batch(batch * d_batch)
    """

    def __init__(self, d_model, n_heads, d_ff=None, dropout=0.1, seg_num=16, use_sparse_hard=True, num_rois=200, num_rand_blocks=10, global_net_name='net1', use_global=False,use_random=False, use_inter_network_l1=True): 
        super(ROIAttentionLayer, self).__init__()
        d_ff = d_ff or 4 * d_model #  512 or 4*256
        print("d_ff:  512 or 4*256 ?",d_ff)

        # roi
        self.roi_attention = AttentionLayer(d_model*seg_num, d_model, n_heads, dropout=dropout, use_sparse=use_sparse_hard, num_rois=num_rois, num_rand_blocks=num_rand_blocks, seed=None, global_net_name=global_net_name, use_global=use_global,use_random=use_random, use_inter_network_l1=use_inter_network_l1) # input dim of QK (after concat)

        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(d_model)
        self.norm = nn.LayerNorm(d_model)
        self.MLP = nn.Sequential(nn.Linear(d_model, d_ff), #256-512
                                 nn.ReLU(),
                                 nn.Linear(d_ff, d_model)) #512-256

    def forward(self, x):    #[32,200,17,256]
        batch, ts_d, seg_num, d_model = x.shape

        qk_input = rearrange(x,'b r s d -> b r (s d)')    #(32,200,16*256)
        v_input=rearrange(x, 'b ts_d seg_num d_model -> (b seg_num) ts_d d_model', b=batch)  #[32*16,200,256]
        
        roi_enc, attentions_test, inter_network_l1 = self.roi_attention(qk_input, qk_input, v_input, batch) 
        #roi_enc=([32*16, 200, 256]) attentions_test=([32, 8, 200, 200]) inter_network_l1=1549.546630859375
        
        roi_enc = v_input + self.dropout(roi_enc) # residual [32*17,200,256]
        # print(f"after roi_in+roi_enc={roi_enc.shape} residual?")
        roi_enc = self.norm(roi_enc) # layer norm [32*17,200,256]
        roi_enc = roi_enc + self.dropout(self.MLP(roi_enc)) # MLP + residual [32*17,200,256]
        # print(f"after MLP + residual roi_enc={roi_enc.shape}")
        roi_out = self.norm(roi_enc)  # layer norm [32*17,200,256]  (b seg_num) ts_d d_model

        # attention score
        # print("roi ", A.shape)   # batch*seg_num, head, roi, roi

        final_out = rearrange(roi_out, '(b seg_num) ts_d d_model -> b ts_d seg_num d_model', ts_d=ts_d,
                              seg_num=seg_num, d_model=d_model) #[32*17,200,256]-[32,200,17,256]
        # print(f"after rearrange output final_out={final_out.shape} ")

        # return final_out, A
        return final_out, attentions_test, inter_network_l1


class Encoder(nn.Module):
    """
    The Three Stage Attention (TSA) Layer
    input/output shape: [batch_size, Data_dim(D), Seg_num(L), d_model]
    time + roi + batch(batch * d_batch)
    """

    def __init__(self, use_encoder, data_dim, d_model, seg_num, d_instance, n_heads, d_ff=None, dropout=0.1, use_sparse_hard=True, num_rois=200, num_rand_blocks=10, global_net_name='net1', use_global=False, use_random=True, use_inter_network_l1=True):
        super(Encoder, self).__init__()
        d_ff = d_ff or 4 * d_model  # 512 or 4*256
        self.use_encoder = use_encoder

        # roi
        self.roi = ROIAttentionLayer(d_model, n_heads, d_ff, dropout=dropout, seg_num=seg_num, use_sparse_hard=use_sparse_hard, num_rois=num_rois, num_rand_blocks=num_rand_blocks, global_net_name=global_net_name, use_global=use_global, use_random=use_random,use_inter_network_l1=use_inter_network_l1)

        # agg roi
        self.roi_proj = nn.Sequential(nn.Linear(data_dim * d_model, d_instance), # 200*256, LLM dim
                                      nn.LayerNorm(d_instance),
                                      nn.ReLU())

    def forward(self, x):         #([32, 200, 16, 256])
        batch, ts_d, seg_num, d_model = x.shape
        
        if self.use_encoder is True:
            batch_enc = x
            roi_enc, attentions_test, inter_network_l1 = self.roi(batch_enc)
            #roi_enc=([32, 200, 16, 256]) attentions_test=([32, 8, 200, 200]) inter_network_l1=1549.54663085937
            
        else:
            roi_enc = x
            attentions_test = torch.zeros((1, 1, 2, 2)).to(x.device)   # placeholder tensor, returns shape like b,8,200,200
            inter_network_l1 = None

        # -------------------------------  ROI Aggregation -------------------------------
        x_enc = rearrange(roi_enc, 'b ts_d seg_num d_model -> b seg_num (ts_d d_model)') # [32, 200, 16, 256]->[32,16, 200*256]
        x_enc = self.roi_proj(x_enc)  # [32,16, 200*256]->[32,16,768 (LLM input dim)]
        
        return x_enc, attentions_test, inter_network_l1
