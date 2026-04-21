import torch.nn as nn
from Function.Function import *
from experiment.PositionalEncoding_e import*
from experiment.Switch_e import *

class DecoderLayer(nn.Module):
    def __init__(self,d_model,h,ExpertNum,Occlusion_ModelName,Occlusion_NIdx,Occlusion_ExpertIdx):
        super(DecoderLayer, self).__init__()
        # —————————————— # 自注意力
        self.SelfMhaLayerNorm = nn_LayerNorm(d_model)
        self.SelfMha = nn.MultiheadAttention(embed_dim=d_model, num_heads=h, batch_first=True)
        # —————————————— # 混合注意力
        self.EncMhaLayerNorm = nn_LayerNorm(d_model)
        self.EncMha = nn.MultiheadAttention(embed_dim=d_model, num_heads=h, batch_first=True)
        # —————————————— # 全连接
        self.FFNLayerNorm = nn_LayerNorm(d_model)
        self.Switch = Switch(d_model,ExpertNum,Occlusion_ModelName,Occlusion_NIdx,Occlusion_ExpertIdx)
    def forward(self,tgt,src,tgt_mask,tgt_pad_mask,src_pad_mask,expert,B,T,D,N,idx_all,N_all,information):
        # —————————————— # 自注意力
        tgt_ = self.SelfMhaLayerNorm(tgt)
        tgt_ = self.SelfMha(tgt_,tgt_,tgt_,key_padding_mask = tgt_pad_mask, attn_mask = tgt_mask,need_weights=False)[0]
        tgt += tgt_
        # —————————————— # 混合注意力
        tgt_ = self.EncMhaLayerNorm(tgt)
        tgt_ = self.EncMha(tgt_,src,src,key_padding_mask=src_pad_mask,need_weights=False)[0]
        tgt += tgt_
        # —————————————— # 全连接
        tgt_ = self.FFNLayerNorm(tgt)
        tgt_,information = self.Switch(tgt_,expert,B,T,D,N,idx_all,N_all,information)
        tgt += tgt_
        return tgt,information

class Decoder(nn.Module):
    def __init__(self,d_model,h,N,vocab_size,ExpertNum,Occlusion_ModelName,Occlusion_NIdx,Occlusion_ExpertIdx):
        super(Decoder, self).__init__()
        # —————————————— # 实例化
        self.tok_embedding = nn.Embedding(vocab_size, d_model)
        self.positionalencoding = PositionalEncoding(d_model)
        self.layers  = nn.ModuleList([DecoderLayer(d_model,h,ExpertNum,Occlusion_ModelName,Occlusion_NIdx,Occlusion_ExpertIdx) for _ in range(N)])
        self.fc_out  = nn.Linear(d_model, vocab_size)
        self.EndLayerNorm = nn_LayerNorm(d_model)
        # —————————————— # 初始化参数
        self.N = N
        self.scale = d_model**0.5
    def forward(self,tgt,src,tgt_mask,tgt_pad_mask,src_pad_mask,expertset,information):
        # —————————————— # 初始化
        # —————— # 词嵌入 & 位置嵌入
        tgt = self.positionalencoding(self.tok_embedding(tgt)*self.scale)
        # —————— # 制作mask_all & idx_all
        token_mask = ~tgt_pad_mask
        B,T,D  = tgt.shape ; N = B * T
        mask_all = token_mask.reshape(N)
        idx_all  = torch.nonzero(mask_all, as_tuple=False).squeeze(1)
        N_all = int(idx_all.numel())
        del token_mask,mask_all
        
        # —————————————— # 前向传播
        for Nidx,(layer,expert) in enumerate(zip(self.layers,expertset)):
            information['CurrentNidx'] = Nidx

            information[f'tgt.{Nidx}'] = Counter()
            if f'tgt_.{Nidx}' not in information:
                information[f'tgt_.{Nidx}'] = Counter()
            tgt,information = layer(tgt,src,tgt_mask,tgt_pad_mask,src_pad_mask,expert,B,T,D,N,idx_all,N_all,information)
        
        # —————————————— # 输出
        tgt = self.EndLayerNorm(tgt)
        output = self.fc_out(tgt)
        return output,information