import torch.nn as nn

class FFNExpert(nn.Module):
    def __init__(self,d_model,d_ff):
        super().__init__()
        self.w_1  = nn.Linear(d_model, d_ff) # 第1层: d_model -> d_ff
        self.ReLU = nn.ReLU()                # 激活函数
        self.w_2  = nn.Linear(d_ff, d_model) # 第2层: d_ff -> d_model
    def forward(self, x):
        return self.w_2(self.ReLU(self.w_1(x)))

class Experts(nn.Module):
    def __init__(self,d_model,d_ff,ExpertsNum,devices):
        super().__init__()
        self.ExpertNum = ExpertsNum
        self.devices = devices
        self.experts = nn.ModuleList([FFNExpert(d_model,d_ff) for _ in range(ExpertsNum)])
    def forward(self,y_all,x_all,gate_all,expert_idx_all):
        for le in range(self.ExpertNum):
            # —————————————— # device统一
            if y_all.device != self.devices[le]: 
                y_all = y_all.to(self.devices[le])
                x_all = x_all.to(self.devices[le])
                gate_all = gate_all.to(self.devices[le])
                expert_idx_all = expert_idx_all.to(self.devices[le])
            # —————————————— # 
            pos = (expert_idx_all == le).nonzero(as_tuple=False).squeeze(1)
            if pos.numel() == 0:
                continue
            g = gate_all.index_select(0, pos)
            y = self.experts[le](x_all[pos])
            y = y * g.unsqueeze(-1)
            y_all[pos] = y # 写回到对应位置
        return y_all.to('cuda:0')
    
class ExpertsSet(nn.Module):
    def __init__(self,d_model,d_ff,ExpertNum,devices,N):
        super().__init__()
        self.src = nn.ModuleList([Experts(d_model,d_ff,ExpertNum,devices) for _ in range(N)])
        self.tgt = nn.ModuleList([Experts(d_model,d_ff,ExpertNum,devices) for _ in range(N)])