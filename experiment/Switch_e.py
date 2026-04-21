import torch
import torch.nn as nn
from collections import Counter
import torch.nn.functional as F

class NetWorkRouter(nn.Module):
    def __init__(self,d_model,ExpertNum):
        super().__init__()
        # —————————————— # 模型参数
        self.linear  = nn.Linear(d_model,ExpertNum,bias=False)
    def forward(self,x_all,ModelName,NIdx,Occlusion_ModelName,Occlusion_NIdx,Occlusion_ExpertIdx):
        logits_all = self.linear(x_all)
        if ModelName == Occlusion_ModelName and NIdx == Occlusion_NIdx:
            logits_all[:,Occlusion_ExpertIdx] = -float("inf")
        expert_idx_all = logits_all.argmax(dim=-1)
        probs_all = F.softmax(logits_all, dim=-1)
        gate_all = probs_all.gather(1, expert_idx_all[:, None]).squeeze(1)
        del logits_all
        return expert_idx_all,gate_all

class Switch(nn.Module):
    def __init__(self,d_model,ExpertNum,Occlusion_ModelName,Occlusion_NIdx,Occlusion_ExpertIdx):
        super().__init__()
        self.router = NetWorkRouter(d_model,ExpertNum)

        self.Occlusion_ModelName = Occlusion_ModelName
        self.Occlusion_NIdx = Occlusion_NIdx
        self.Occlusion_ExpertIdx = Occlusion_ExpertIdx

    def forward(self,x,experts,B,T,D,N,idx_all,N_all,information):
        # —————————————— # 参数初始化
        x_flat = x.reshape(N, D)                # [N,D]
        x_all = x_flat.index_select(0, idx_all) # [N_all,D]
        expert_idx_all,gate_all = self.router(x_all,information['CurrentModelName'],information['CurrentNidx'],self.Occlusion_ModelName,self.Occlusion_NIdx,self.Occlusion_ExpertIdx)     # [N_all]
        
        # —————————————— # 统计信息
        information[f"{information['CurrentModelName']}.{information['CurrentNidx']}"] += Counter(expert_idx_all.tolist())

        # —————————————— # 本地专家计算
        y_all = torch.zeros((N_all, D), device='cuda:0', dtype=x.dtype)
        y_all = experts(y_all,x_all,gate_all,expert_idx_all)
        
        # —————————————— # 返回完整参数
        y_flat = torch.zeros((N, D), device='cuda:0', dtype=x.dtype)
        y_flat.index_copy_(0, idx_all, y_all)
        y = y_flat.view(B, T, D)
        return y,information