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

    def forward(self, queries, keys, values,b): # Q K V shapes: [32*17, 200, 8, 32]    (32,200,8,544) (32,200,8,544)  (32*17,200,8,32)
        
        _, _, _, E = queries.shape  #B=32*17 L=200,H=8,E=32
        # _, S, _, D = values.shape
        
        BP,_,_,_=values.shape
        seg_num=BP//b
        
        scale = self.scale or 1. / sqrt(E)
       
        scores = torch.einsum("blhe,bshe->bhls", queries, keys) #A=QK=[32*17, 8, 200, 200]  (32,8,200,200)
        A = self.dropout(torch.softmax(scale * scores, dim=-1))#A=QK=[32*17, 8, 200, 200] (32,8,200,200)

        A_expanded = A.repeat_interleave(seg_num, dim=0)

        V = torch.einsum("bhls,bshd->blhd", A_expanded, values) #QKV=QA=[32*17,200,8, 32]      (32,8,200,200) (32*17,200,8,32)
        
        ##########################################################A!!############################################
        #A1=rearrange(A, '(b seg_num) head_num roi1 roi2 -> b seg_num head_num roi1 roi2',b=b,seg_num=B//b) 
        return V.contiguous(), A
        #return V.contiguous()


class AttentionLayer(nn.Module):
    """
    The Multi-head Self-Attention (MSA) Layer in roi dimension
    """

    def __init__(self, d_model_qk, d_model_v,n_heads, d_keys=None, d_values=None, mix=True, dropout=0.1):  #d_model=256*seg_num
        super(AttentionLayer, self).__init__()

        d_keys = d_keys or (d_model_qk // n_heads) #None or (256//8)=32     256*17//8 =544
        
        d_values = d_values or (d_model_v // n_heads) #None or 32   32      256//8 = 32
        # print(f"d_keys={d_keys} d_values={d_values} ")

        self.inner_attention = FullAttention(scale=None, attention_dropout=dropout)

        self.query_projection = nn.Linear(d_model_qk, d_keys * n_heads) #256-32*8      256*17-544*8
        self.key_projection = nn.Linear(d_model_qk, d_keys * n_heads) #256-32*8        256*17-544*8
        self.value_projection = nn.Linear(d_model_v, d_values * n_heads) #256-32*8     256-32*8
        
        # print(f"self.query_projection={self.query_projection} self.key_projection={self.key_projection}  self.value_projection={self.value_projection}")
        
        self.out_projection = nn.Linear(d_values * n_heads, d_model_v) #32*8-256
        self.n_heads = n_heads 
        self.mix = mix

    def forward(self, queries, keys, values,batch): #[32*17,200,256] [32*17,200,256] [32*17,200,256]   (32,200,17*256)  (32,200,17*256)  (32*17,200,256)

        BP,_,_,_=values.shape #BP=32*17
        B, L, _ = queries.shape #P=32 L=200 S=200 H=8
        _, S, _ = keys.shape
        H = self.n_heads
        #print(f'BP={BP} B={B} L={L} S={S} H={H} ')

        queries = self.query_projection(queries).view(B, L, H, -1)   #[32*17,200,256]-[32*17,200,256]-[32*17, 200, 8, 32] (32,200,17*256)-(32,200,17*256)-(32,200,8,544)
        keys = self.key_projection(keys).view(B, S, H, -1)           #[32*17,200,256]-[32*17,200,256]-[32*17, 200, 8, 32] (32,200,17*256)-(32,200,17*256)-(32,200,8,544)
        values = self.value_projection(values).view(BP, S, H, -1)     #[32*17,200,256]-[32*17,200,256]-[32*17, 200, 8, 32] (32*17,200,256)-(32*17,256)-(32*17,200,8,32)

        #############################################A#########################################################
        #out = self.inner_attention(queries, keys,values,)    # QKV= [32*17,200,8, 32]
        out,attentions = self.inner_attention(queries, keys,values,batch)   #(32*17,200,8,32)

        if self.mix:
            out = out.transpose(2, 1).contiguous() #[32*17,200,8, 32]-[32*17,8,200, 32]

        # Merge multi-head into one
        out = out.view(BP, L, -1) #[32*17,8,200, 32]-[32*17,200,32*8]  ([544, 8, 200, 32])
        # Linear layer [32*17,200,32*8]-[32*17,200,32*8]

        # return self.out_projection(out), A
        return self.out_projection(out),attentions
