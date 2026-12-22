import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, repeat
import numpy as np

from math import sqrt


class FullAttention(nn.Module):
    '''
    The Attention operation
    '''

    def __init__(self, scale=None, attention_dropout=0.1):
        super(FullAttention, self).__init__()
        self.scale = scale
        self.dropout = nn.Dropout(attention_dropout)

    def forward(self, queries, keys, values,b): 
        
        _, _, _, E = queries.shape  
        
        BP,_,_,_=values.shape
        seg_num=BP//b
        
        scale = self.scale or 1. / sqrt(E)
       
        scores = torch.einsum("blhe,bshe->bhls", queries, keys) 
        A = self.dropout(torch.softmax(scale * scores, dim=-1))

        A_expanded = A.repeat_interleave(seg_num, dim=0)

        V = torch.einsum("bhls,bshd->blhd", A_expanded, values) 
        return V.contiguous(), A
        #return V.contiguous()


class AttentionLayer(nn.Module):
    """
    The Multi-head Self-Attention (MSA) Layer in roi dimension
    """

    def __init__(self, d_model_qk, d_model_v,n_heads, d_keys=None, d_values=None, mix=True, dropout=0.1):  
        super(AttentionLayer, self).__init__()

        d_keys = d_keys or (d_model_qk // n_heads) 
        
        d_values = d_values or (d_model_v // n_heads) 

        self.inner_attention = FullAttention(scale=None, attention_dropout=dropout)

        self.query_projection = nn.Linear(d_model_qk, d_keys * n_heads) 
        self.key_projection = nn.Linear(d_model_qk, d_keys * n_heads) 
        self.value_projection = nn.Linear(d_model_v, d_values * n_heads) 
        
        # print(f"self.query_projection={self.query_projection} self.key_projection={self.key_projection}  self.value_projection={self.value_projection}")
        
        self.out_projection = nn.Linear(d_values * n_heads, d_model_v) 
        self.n_heads = n_heads 
        self.mix = mix

    def forward(self, queries, keys, values,batch):

        BP,_,_,_=values.shape
        B, L, _ = queries.shape 
        _, S, _ = keys.shape
        H = self.n_heads
        #print(f'BP={BP} B={B} L={L} S={S} H={H} ')

        queries = self.query_projection(queries).view(B, L, H, -1)   
        keys = self.key_projection(keys).view(B, S, H, -1)         
        values = self.value_projection(values).view(BP, S, H, -1)   

       
        out,attentions = self.inner_attention(queries, keys,values,batch)

        if self.mix:
            out = out.transpose(2, 1).contiguous() 
        out = out.view(BP, L, -1) 

        # return self.out_projection(out), A
        return self.out_projection(out),attentions
