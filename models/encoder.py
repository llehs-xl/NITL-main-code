
import torch.nn as nn
from einops import rearrange
from models.attn import AttentionLayer
import numpy as np
import torch


class ROIAttentionLayer(nn.Module):

    def __init__(self, d_model, n_heads, d_ff=None, dropout=0.1, seg_num=16, use_sparse_hard=True, num_rois=200, num_rand_blocks=10, global_net_name='net1', use_global=False,use_random=False, use_inter_network_l1=True): 
        super(ROIAttentionLayer, self).__init__()
        d_ff = d_ff or 4 * d_model 
        print("d_ff:  512 or 4*256 ?",d_ff)

        # Per-head query/key dimensions for the Cam-CAN and NKI-RS atlases.
        d_keys = {200: 512, 264: 256}.get(num_rois)
        self.roi_attention = AttentionLayer(d_model*seg_num, d_model, n_heads, d_keys=d_keys, dropout=dropout, use_sparse=use_sparse_hard, num_rois=num_rois, num_rand_blocks=num_rand_blocks, seed=None, global_net_name=global_net_name, use_global=use_global,use_random=use_random, use_inter_network_l1=use_inter_network_l1)

        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(d_model)
        self.norm = nn.LayerNorm(d_model)
        self.MLP = nn.Sequential(nn.Linear(d_model, d_ff), 
                                 nn.ReLU(),
                                 nn.Linear(d_ff, d_model)) 

    def forward(self, x):    
        batch, ts_d, seg_num, d_model = x.shape

        qk_input = rearrange(x,'b r s d -> b r (s d)') 
        v_input=rearrange(x, 'b ts_d seg_num d_model -> (b seg_num) ts_d d_model', b=batch)
        
        roi_enc, attentions_test, inter_network_l1 = self.roi_attention(qk_input, qk_input, v_input, batch) 
        
        roi_enc = v_input + self.dropout(roi_enc)
        roi_enc = self.norm(roi_enc)
        roi_enc = roi_enc + self.dropout(self.MLP(roi_enc))
        roi_out = self.norm(roi_enc)

        final_out = rearrange(roi_out, '(b seg_num) ts_d d_model -> b ts_d seg_num d_model', ts_d=ts_d,
                              seg_num=seg_num, d_model=d_model)

        return final_out, attentions_test, inter_network_l1


class Encoder(nn.Module):
    """
    The Three Stage Attention (TSA) Layer
    input/output shape: [batch_size, Data_dim(D), Seg_num(L), d_model]
    time + roi + batch(batch * d_batch)
    """

    def __init__(self, use_encoder, data_dim, d_model, seg_num, d_instance, n_heads, d_ff=None, dropout=0.1, use_sparse_hard=True, num_rois=200, num_rand_blocks=10, global_net_name='net1', use_global=False, use_random=True, use_inter_network_l1=True):
        super(Encoder, self).__init__()
        d_ff = d_ff or 4 * d_model
        self.use_encoder = use_encoder

        self.roi = ROIAttentionLayer(d_model, n_heads, d_ff, dropout=dropout, seg_num=seg_num, use_sparse_hard=use_sparse_hard, num_rois=num_rois, num_rand_blocks=num_rand_blocks, global_net_name=global_net_name, use_global=use_global, use_random=use_random,use_inter_network_l1=use_inter_network_l1)

        self.roi_proj = nn.Sequential(nn.Linear(data_dim * d_model, d_instance),
                                      nn.LayerNorm(d_instance),
                                      nn.ReLU())

    def forward(self, x):
        batch, ts_d, seg_num, d_model = x.shape
        
        if self.use_encoder is True:
            batch_enc = x
            roi_enc, attentions_test, inter_network_l1 = self.roi(batch_enc)
            
        else:
            roi_enc = x
            attentions_test = torch.zeros((1, 1, 2, 2)).to(x.device)
            inter_network_l1 = None

        x_enc = rearrange(roi_enc, 'b ts_d seg_num d_model -> b seg_num (ts_d d_model)')
        x_enc = self.roi_proj(x_enc)
        
        return x_enc, attentions_test, inter_network_l1

