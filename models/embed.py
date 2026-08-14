import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, repeat

import math


class DSW_embedding(nn.Module):
    def __init__(self, seg_len, d_model):
        super(DSW_embedding, self).__init__()
        self.seg_len = seg_len

        self.linear = nn.Linear(seg_len, d_model) # (seg_len, d_model)

    def forward(self, x): # [32,200,16+1,16]
        # input x : batch_size, ts, roi
        batch, ts_dim, seg_num, ts_len = x.shape

        x = rearrange(x, 'b d seg_num d_model -> (b d seg_num) d_model', b=batch, d=ts_dim) #[32*200*17,16]
        x_embed = self.linear(x) # [32*200*17,16]->[32*200*17,256]
        x_embed = rearrange(x_embed, '(b d seg_num) d_model -> b d seg_num d_model', b=batch, d=ts_dim) # [32*200*17,256]->[32,200,17,256]

        return x_embed
