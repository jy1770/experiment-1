import torch
import torch.nn as nn

class Transformer(nn.Module):
    def __init__(self, encoder,decoder,PadId,h,device):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.PadId   = PadId
        self.device  = device
        self.h = h
    def make_src_mask(self, src):
        return src == self.PadId
    def make_tgt_mask(self, tgt):
        B  , L = tgt.shape[0] , tgt.shape[1]
        tgt_pad_mask = (tgt != self.PadId).unsqueeze(1)
        tgt_sub_mask = torch.tril(torch.ones((L,L), device=self.device)).bool()
        tgt_mask = ~ (tgt_pad_mask & tgt_sub_mask)
        return tgt_mask.unsqueeze(1).expand(B, self.h, L, L).reshape(B*self.h, L, L) , tgt == self.PadId
    def forward_Encoder(self,src,expertsset,information):
        information['CurrentModelName'] = 'src'
        src_pad_mask          = self.make_src_mask(src)
        src,information = self.encoder(src,src_pad_mask,expertsset.src,information)
        return src,src_pad_mask,information
    def forward_Decoder(self,tgt,src,src_pad_mask,expertsset,information):
        information['CurrentModelName'] = 'tgt'
        tgt_mask,tgt_pad_mask = self.make_tgt_mask(tgt)
        output,information = self.decoder(tgt,src,tgt_mask,tgt_pad_mask,src_pad_mask,expertsset.tgt,information)
        return output,information