import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, repeat
import numpy as np
from utils.tools import visualize_network_matrix, analyze_network_connections
from math import sqrt


def create_brain_network_sparse_mask(num_rois=200, num_rand_blocks=10, seed=None, global_net_name="net1", use_global=True, use_random=True):
    """
    Build a sparse attention mask based on brain network structure.

    Args:
        num_rois: number of ROIs, 200 or 264
        num_rand_blocks: number of random attention connections per ROI
        seed: random seed
        global_net_name: name of the global network
        use_global: whether to use the global network, default True
        use_random: whether to use random connections, default True

    Returns:
        mask: [num_rois, num_rois] bool mask, True keeps attention, False masks it
        inter_network_mask: [num_rois, num_rois] bool mask, True for inter-network connections
        roi_to_net: [num_rois] array, network index of each ROI
    """
    
    if num_rois == 200:
        # ROI grouping for 9 brain networks (200 ROIs)
        net1 = np.array([0, 3, 9, 15, 17, 23, 25, 30, 31, 32, 35, 36, 44, 58, 59, 60, 67, 92, 106, 110, 126, 128])
        net2 = np.array([1, 4, 13, 18, 22, 29, 37, 40, 48, 51, 52, 54, 55, 56, 57, 62, 63, 76, 95, 96])
        net3 = np.array([2, 5, 7, 8, 12, 14, 16, 19, 21, 24, 26, 28, 33, 34, 38, 42, 46, 47, 64, 65, 72, 82, 87, 91, 100, 132, 136])
        net4 = np.array([10, 39, 49, 50, 53, 73, 75, 77, 80, 81, 88, 89, 94, 102, 105, 122, 130, 133, 146, 154, 163, 164, 177])
        net5 = np.array([11, 20, 27, 41, 69, 70, 71, 74, 78, 83, 84, 86, 90, 97, 107, 117, 121, 123, 124, 140, 153, 159, 160, 162, 167, 170, 174, 181, 189])
        net6 = np.array([43, 45, 61, 98, 103, 131, 134, 141, 142, 143, 145, 149, 152, 156, 157, 168, 171, 198])
        net7 = np.array([111, 116, 119, 135, 148, 151, 158, 161, 165, 173, 176, 178, 180, 182, 185, 187, 188, 190, 191, 192, 193, 199])
        net8 = np.array([68, 85, 93, 104, 108, 112, 113, 118, 120, 129, 139, 147, 150, 155, 175, 179, 183, 194, 195])
        net9 = np.array([6, 66, 79, 99, 101, 109, 114, 115, 125, 127, 137, 138, 144, 166, 169, 172, 184, 186, 196, 197])
        nets = [net1, net2, net3, net4, net5, net6, net7, net8, net9]
        
    elif num_rois == 264:
        # ROI grouping for 6 brain networks (264 ROIs, from 264_AP_6.xlsx)
        # Note: ROI indices are 0-based for Python
        net1 = np.array([14,15,16,17,18,20,21,22,23,24,26,27,28,30,31,33,34,35,36,37,38,39,40,41,42,43,44,45,50,51,54,60,63,66,68,69,70,72,135,158,159,162,166,224,228,230,231,242,244,245])
        net2=np.array([4,5,8,10,74,77,82,83,84,85,86,87,88,90,91,92,93,95,96,97,98,100,101,103,104,105,106,107,109,110,111,113,115,118,119,120,129,132,133,134,138,176,180,184,189,191,192,193,194,195,196,197,199,203,206,217,220,248])
        net3=np.array([0,1,3,6,7,9,11,53,73,75,89,94,108,123,124,125,139,140,141,142,144,145,146,147,148,149,150,152,153,154,156,157,160,161,164,167,168,169,170,171,172,174,225,246,247])
        net4=np.array([2,46,47,49,52,55,56,57,58,59,64,67,76,112,121,151,177,179,181,187,188,200,201,202,205,207,208,209,210,211,212,213,214,215,216,218,219,221,222,223,226,227,229,232,233,243])
        net5=np.array([61,62,65,78,80,81,99,102,114,116,117,122,126,127,128,130,131,136,137,173,175,182,183,186,234,235,236,237,238,239,240,241,249,252])
        net6=np.array([12,13,19,25,29,32,48,71,79,143,155,163,165,178,185,190,198,204,250,251,253,254,255,256,257,258,259,260,261,262,263])
        nets = [net1, net2, net3, net4, net5, net6]
        
    else:
        raise ValueError(f"Unsupported num_rois: {num_rois}, only 200 or 264 are supported")
    
    # map each ROI to its network [200]
    roi_to_net = np.zeros(num_rois, dtype=np.int32)
    for net_idx, net in enumerate(nets):
        for roi in net:
            roi_to_net[roi] = net_idx
    
    # initialize mask matrix, all False (masked)
    mask = np.zeros((num_rois, num_rois), dtype=bool)

    # Rule 1: global network (optional)
    if use_global is True:
        if num_rois == 200:
            net_name={"net1":net1,"net2":net2,"net3":net3,"net4":net4,"net5":net5,"net6":net6,"net7":net7,"net8":net8,"net9":net9}
        elif num_rois == 264:
            net_name={"SMN":net1,"DMN":net2,"OCC":net3,"SN":net4,"Temp":net5,"FPN":net6}
        
        if global_net_name in net_name:
            global_net = net_name[global_net_name]
            for roi in global_net:
                mask[roi, :] = True  # global network ROIs attend to all ROIs
                mask[:, roi] = True  # all ROIs attend to global network ROIs
        else:
            print(f"Warning: global network {global_net_name} does not exist for num_rois={num_rois}, skipping global network setup")
    
    # Rule 2: keep intra-network attention
    for net in nets:
        for i in net:
            for j in net:
                mask[i, j] = True
    
    # Rule 3: random attention
    if use_random is True:
        if seed is not None:
            np.random.seed(seed)
        
        for i in range(num_rois):
            # find ROIs not yet connected to current ROI (mask is False)
            unconnected = np.where(~mask[i, :])[0]

            if len(unconnected) > 0:
                # randomly select num_rand_blocks unconnected ROIs
                num_to_select = min(num_rand_blocks, len(unconnected))
                random_rois = np.random.choice(unconnected, size=num_to_select, replace=False)
                mask[i, random_rois] = True
    
    # build inter-network mask for L1 regularization [200, 200]
    inter_network_mask = np.zeros((num_rois, num_rois), dtype=bool)
    for i in range(num_rois):
        for j in range(num_rois):
            # mark as inter-network connection if ROIs belong to different networks
            if roi_to_net[i] != roi_to_net[j]:
                inter_network_mask[i, j] = True

    return mask, inter_network_mask, roi_to_net


class FullAttention(nn.Module):
    '''
    The Attention operation
    '''

    def __init__(self, scale=None, attention_dropout=0.1, use_sparse=False, num_rois=200, num_rand_blocks=3, seed=None, global_net_name="net1", use_global=True, use_random=True, use_inter_network_l1=False):
        super(FullAttention, self).__init__()
        self.scale = scale
        self.dropout = nn.Dropout(attention_dropout)
        self.use_sparse = use_sparse
        self.use_inter_network_l1 = use_inter_network_l1
        
        # create sparse mask if sparse attention is used
        if self.use_sparse is True:
            sparse_mask, inter_network_mask, roi_to_net = create_brain_network_sparse_mask(
                num_rois=num_rois, 
                num_rand_blocks=num_rand_blocks, 
                seed=seed,
                global_net_name=global_net_name,
                use_global=use_global,
                use_random=use_random
            )
            # convert numpy mask to torch tensor and register as buffer (not trained but saved with the model)
            self.register_buffer('sparse_mask', torch.from_numpy(sparse_mask).float())
            self.register_buffer('inter_network_mask', torch.from_numpy(inter_network_mask).float())
            self.register_buffer('roi_to_net', torch.from_numpy(roi_to_net).long())
        else:
            self.sparse_mask = None
            self.inter_network_mask = None
            self.roi_to_net = None

    def forward(self, queries, keys, values, b): # Q K=(32,200,8,512) V=[32*16,200,8,32] 
        
        _, _, _, E = queries.shape  #E=512
        BP,_,_,_=values.shape  #BP=32*16
        seg_num=BP//b   #32*16//32=16
        scale = self.scale or 1. / sqrt(E)
        
        # A = QK [32,8,200,200]
        scores = torch.einsum("blhe,bshe->bhls", queries, keys)
        
        # compute L1 regularization of inter-network connections on raw scores (before softmax)
        inter_network_l1 = None
        if self.use_inter_network_l1 is True and self.inter_network_mask is not None:
            # inter_network_mask: [200, 200], scores: [B, H, 200, 200]
            inter_mask_expanded = self.inter_network_mask.unsqueeze(0).unsqueeze(0)  # [1, 1, 200, 200]

            # if sparse mask is used, regularize only inter-network connections not randomly kept
            if self.use_sparse is True and self.sparse_mask is not None:
                mask_expanded = self.sparse_mask.unsqueeze(0).unsqueeze(0)
                # unkept inter-network connections = inter_network_mask AND (NOT sparse_mask)
                inter_connections_to_regularize = inter_mask_expanded * (1 - mask_expanded)
            else:
                inter_connections_to_regularize = inter_mask_expanded

            # extract scores of connections to regularize and compute L1 norm
            inter_network_scores = scores * inter_connections_to_regularize
            # count valid connections to avoid division by zero
            num_connections = inter_connections_to_regularize.sum()
            if num_connections > 0:
                batch_size, num_heads = scores.shape[0], scores.shape[1]
                inter_network_l1 = torch.abs(inter_network_scores).sum() / (num_connections * batch_size * num_heads)
            else:
                inter_network_l1 = torch.tensor(0.0, device=scores.device)
        
        # Note: no hard mask applied; L1 regularization sparsifies inter-network connections
        # only intra-network and randomly kept connections keep original weights; inter-network ones shrink via L1

        A = self.dropout(torch.softmax(scale * scores, dim=-1))
        
        # seg_num = seg_num.to(A.device)  ############################ needed when computing para ##############################
        
        A_expanded = A.repeat_interleave(seg_num, dim=0)  #(32,8,200,200)-(32*16,8,200,200)
        
        # V = AV [32*16,200,8,32]
        V = torch.einsum("bhls,bshd->blhd", A_expanded, values)
    
        return V.contiguous(), A, inter_network_l1
     

class AttentionLayer(nn.Module):
    """
    The Multi-head Self-Attention (MSA) Layer in roi dimension
    """

    def __init__(self, d_model_qk, d_model_v, n_heads, d_keys=None, d_values=None, mix=True, dropout=0.1, use_sparse=False, num_rois=200, num_rand_blocks=3, seed=None, global_net_name='net1', use_global=True, use_random=True, use_inter_network_l1=False):  #d_model=256*seg_num
        super(AttentionLayer, self).__init__()

        d_keys = d_keys or (d_model_qk // n_heads)    #None or (256*16//8)=512 
        d_values = d_values or (d_model_v // n_heads) #256//8 = 32

        self.inner_attention = FullAttention(
            scale=None, 
            attention_dropout=dropout,
            use_sparse=use_sparse,
            num_rois=num_rois,
            num_rand_blocks=num_rand_blocks,
            seed=seed,
            global_net_name=global_net_name,
            use_global=use_global,
            use_random=use_random,
            use_inter_network_l1=use_inter_network_l1
        )

        self.query_projection = nn.Linear(d_model_qk, d_keys * n_heads)  #256*16-512*8
        self.key_projection = nn.Linear(d_model_qk, d_keys * n_heads)    #256*16-512*8
        self.value_projection = nn.Linear(d_model_v, d_values * n_heads) #256-32*8
        
        self.out_projection = nn.Linear(d_values * n_heads, d_model_v)  #32*8-256
        self.n_heads = n_heads 
        self.mix = mix

    def forward(self, queries, keys, values, batch):#(32,200,16*256)  (32,200,16*256)  (32*16,200,256) 
        
        #print(f"in attention layer: queries={queries.shape} keys={keys.shape} values={values.shape} ")
        BP,_,_=values.shape     #BP=32*16
        B, L, _ = queries.shape #B=32 L=200 S=200 H=8
        _, S, _ = keys.shape
        H = self.n_heads
        
        queries = self.query_projection(queries).view(B, L, H, -1)#(32,200,16*256)-(32,200,16*256)-(32,200,8,512)
        keys = self.key_projection(keys).view(B, S, H, -1)   #(32,200,16*256)-(32,200,16*256)-(32,200,8,512) 
        values = self.value_projection(values).view(BP, S, H, -1)#(32*16,200,256)-(32*16,200,256)-(32*16,200,8,32)   
        out, attentions, inter_network_l1 = self.inner_attention(queries, keys, values, batch)#(32*16,200,8,32)  attentions=torch.Size([32, 8, 200, 200]) 
        
        if self.mix:
            out = out.transpose(2, 1).contiguous()  #[32*16,200,8,32]-[32*16,8,200,32]

        out = out.view(BP, L, -1)     # merge heads [32*16,8,200, 32]-[32*16,200,32*8]
        
        return self.out_projection(out), attentions, inter_network_l1
