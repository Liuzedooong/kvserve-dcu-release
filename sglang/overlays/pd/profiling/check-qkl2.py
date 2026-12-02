import torch
from gdn_qkl2 import fused
fused(torch.randn((8192,5120),device="cuda",dtype=torch.bfloat16))
