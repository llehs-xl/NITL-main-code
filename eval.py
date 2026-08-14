import os

import numpy as np
import torch
from scipy.stats import pearsonr

root_path = "data/xiaoxi/Project"
path = "roi+batch+MIT/CamcanAge/results/只一个iam/CamCAN-age/sl8_dm8_db1024_df512_dfr1024_di512_el3_nh8_id2_dr0"

pred = torch.tensor(np.load(os.path.join(root_path, path, "pred.npy")))
true = torch.tensor(np.load(os.path.join(root_path, path, "true.npy")))

print(pred.shape)
cor = pearsonr(true, pred)[0]
print(cor)