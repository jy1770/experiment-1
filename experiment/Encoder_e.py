import torch.nn as nn
from Function.Function import *
from experiment.PositionalEncoding_e import*
from experiment.Switch_e import *
from collections import Counter

class EncoderLayer(nn.Module):
    def __init__(self,d_model,h,ExpertNum,Occlusion_ModelName,Occlusion_NIdx,Occlusion_ExpertIdx):
        super(EncoderLayer, self).__init__()
        # —————————————— # 自注意力
        self.MhaLayerNorm = nn_LayerNorm(d_model)
        self.SelfMha = nn.MultiheadAttention(embed_dim=d_model,num_heads=h,batch_first=True)
        # —————————————— # 全连接
        self.FFNLayerNorm = nn_LayerNorm(d_model)
        self.Switch = Switch(d_model,ExpertNum,Occlusion_ModelName,Occlusion_NIdx,Occlusion_ExpertIdx)
    def forward(self,src,src_pad_mask,expert,B,T,D,N,idx_all,N_all,information):
        # —————————————— # 自注意力
        src_ = self.MhaLayerNorm(src)
        src_ = self.SelfMha(src_,src_,src_,key_padding_mask=src_pad_mask,need_weights=False)[0]
        src += src_
        # —————————————— # 全连接
        src_ = self.FFNLayerNorm(src)
        src_,information = self.Switch(src_,expert,B,T,D,N,idx_all,N_all,information)
        src += src_
        return src,information

class Encoder(nn.Module):
    def __init__ (self,d_model,h,N,vocab_size,ExpertNum,Occlusion_ModelName,Occlusion_NIdx,Occlusion_ExpertIdx):
        super(Encoder, self).__init__()
        # —————————————— # 实例化
        self.tok_embedding = nn.Embedding(vocab_size, d_model)
        self.positionalencoding = PositionalEncoding(d_model)
        self.layers  = nn.ModuleList([EncoderLayer(d_model,h,ExpertNum,Occlusion_ModelName,Occlusion_NIdx,Occlusion_ExpertIdx) for _ in range(N)])
        self.EndLayerNorm = nn_LayerNorm(d_model)
        # —————————————— # 初始化参数
        self.N = N
        self.scale = d_model**0.5
    def forward(self,src,src_pad_mask,expertset,information):
        # —————————————— # 初始化
        # —————— # 词嵌入 & 位置嵌入
        src = self.positionalencoding(self.tok_embedding(src)*self.scale) # 词嵌入
        # —————— # 制作mask_all & idx_all
        token_mask = ~src_pad_mask
        B,T,D  = src.shape
        N = B * T
        mask_all = token_mask.reshape(N)
        idx_all  = torch.nonzero(mask_all, as_tuple=False).squeeze(1)
        N_all = int(idx_all.numel())
        del token_mask,mask_all

        # —————————————— # 前向传播
        for Nidx,(layer,expert) in enumerate(zip(self.layers,expertset)):
            information['CurrentNidx'] = Nidx
            if f'src.{Nidx}' not in information:
                information[f'src.{Nidx}'] = Counter()
            src,information = layer(src,src_pad_mask,expert,B,T,D,N,idx_all,N_all,information)
        
        # —————————————— # 输出
        src = self.EndLayerNorm(src)
        return src,information