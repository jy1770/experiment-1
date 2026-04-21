import re
import os
import torch # PyTorch 版本: 2.9.1+cu128
import argparse
import sacrebleu
import sentencepiece as spm
from tqdm import tqdm
from experiment.Config_e import *

SEG_RE = re.compile(r"<seg[^>]*>(.*?)</seg>")

def read_sgm_segs(path: str, lowercase: bool = False):
    segs = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            m = SEG_RE.search(line)
            if m:
                txt = m.group(1).strip()
                if lowercase:
                    txt = txt.lower()
                segs.append(txt)
    return segs

def get_FilePath(args):
    SrcFilePath = f'{args.DataPath}Data/TestData/newstest2014-{args.SrcName+args.TgtName}-src.{args.SrcName}.sgm'
    RefFilePath = f'{args.DataPath}Data/TestData/newstest2014-{args.SrcName+args.TgtName}-ref.{args.TgtName}.sgm'
    if not os.path.exists(SrcFilePath):
        SrcFilePath = f'{args.DataPath}Data/TestData/newstest2014-{args.TgtName+args.SrcName}-src.{args.SrcName}.sgm'
        RefFilePath = f'{args.DataPath}Data/TestData/newstest2014-{args.TgtName+args.SrcName}-ref.{args.TgtName}.sgm'

    return SrcFilePath,RefFilePath

def Greedy(args: argparse.Namespace):
    information = {'CurrentModelName':' ','CurrentNidx':0}

    # —————————————— # 初始化地址参数 & 初始化参数 & 初始化模型
    BPEPath  = f'{args.DataPath}Data/TrainData/BPE-{args.SrcName}-{args.TgtName}.model'
    SrcFilePath,RefFilePath = get_FilePath(args)
    device, tgt_texts = 'cuda:0', []
    BPE = spm.SentencePieceProcessor(BPEPath)
    BosId, EosId, PadId = BPE.bos_id(), BPE.eos_id(), BPE.pad_id()
    modelconfig = Config(args, PadId, device)
    model = modelconfig.load_model()

    # —————————————— # 获取参考集
    src_lines = read_sgm_segs(SrcFilePath, lowercase=True)
    ref_texts = read_sgm_segs(RefFilePath, lowercase=True)

    # —————————————— # 预先 BPE 编码（避免循环里频繁 Encode）
    src_ids_list = []
    for s in src_lines:
        ids = [BosId] + BPE.Encode(s.rstrip().lower())  + [EosId]
        src_ids_list.append(ids)

    # —————————————— # 开始实验
    model = model.eval()
    
    
    if args.Occlusion_ModelName == 'None':
        pbar = tqdm(total=len(range(0, len(src_ids_list), args.batch_size)), desc=f"num:{args.num}", mininterval=1, ncols=100)
    else:
        pbar = tqdm(total=len(range(0, len(src_ids_list), args.batch_size)), desc=f'ModelName:{args.Occlusion_ModelName}  Nidx:{args.Occlusion_NIdx}  ExpertIdx:{args.Occlusion_ExpertIdx}', mininterval=1, ncols=100)


    with torch.inference_mode(): # inference_mode 比 no_grad 更快/更省
        for st in range(0, len(src_ids_list), args.batch_size):
            batch_ids = src_ids_list[st: st + args.batch_size]
            B = len(batch_ids)
            max_src = max(len(x) for x in batch_ids)

            # ——— src padding -> (B, Lsrc)
            src = torch.full((B, max_src), PadId, device=device, dtype=torch.long)
            for i, ids in enumerate(batch_ids):
                src[i, :len(ids)] = torch.tensor(ids, device=device)

            # ——— Encoder 一次跑完
            src,src_pad_mask,information = model.transformer.forward_Encoder(src,model.expertsSet,information)

            # ——— Greedy 解码
            tgt = torch.full((B, 1), BosId, device=device, dtype=torch.long)
            finished = torch.zeros((B,), device=device, dtype=torch.bool)
            
            for _ in range(args.max_len):
                out,information = model.transformer.forward_Decoder(tgt, src, src_pad_mask, model.expertsSet,information)  # (B, t, V)

                # 取最后一步 logits
                logits = out[:, -1, :].clone()  # (B, V)

                # ✅关键1：禁止生成 PAD（建议也禁 BOS）
                logits[:, PadId] = -1e9
                logits[:, BosId] = -1e9  # 可选但强烈推荐

                # greedy 选 token
                next_id = logits.argmax(dim=-1)  # (B,)

                # 已完成的句子不再增长：对“之前就 finished 的样本”强制输出 Pad（保持张量形状稳定）
                next_id = torch.where(finished, torch.full_like(next_id, PadId), next_id)

                # ✅关键2：finished 只由 EOS 决定（不要把 PAD 当 EOS）
                newly_finished = (next_id == EosId)
                finished = finished | newly_finished

                # append
                tgt = torch.cat([tgt, next_id.unsqueeze(1)], dim=1)

                if finished.all():
                    for i in range(args.N):
                        information[f'tgt_.{i}'] += information[f'tgt.{i}'] 
                    break
            else:
                for i in range(args.N):
                    information[f'tgt_.{i}'] += information[f'tgt.{i}'] 

            # ——— 转回文本：去掉 Bos；遇到 Eos/Pad 截断
            tgt_cpu = tgt[:, 1:].tolist()
            for seq in tgt_cpu:
                cut = []
                for tid in seq:
                    if tid == EosId or tid == PadId:
                        break
                    cut.append(tid)
                tgt_texts.append(BPE.DecodeIds(cut))

            pbar.update(1)
    pbar.close()
    bleu = sacrebleu.corpus_bleu(tgt_texts, [ref_texts])
    print(bleu)
    print("BLEU =", bleu.score)

    if args.num == 100000:
        for ModelName in ['src','tgt_']:
            for i in range(args.N):
                if ModelName == 'src':
                    print(f'\nsrc.{i} : ',end='')
                else:
                    print(f'\ntgt.{i} : ',end='')
                counter = information[f'{ModelName}.{i}']
                for j in range(args.ExpertNum):
                    print(f'{counter[j]:<8}',end=' ')

def function(args: argparse.Namespace):
    Greedy(args)

def add_subparser(subparsers: argparse._SubParsersAction, parents=None):
    if parents is None:
        parents = []
    parser = subparsers.add_parser('experiment', help='数据处理',parents=parents)
    group = parser.add_argument_group('训练参数')
    # —————————————— # 训练参数
    group.add_argument("--max_len"       , default=300, type=str2int, help="最长句子长度")
    group.add_argument("--num"           , default=0  , type=str2int, help='评估模型的编号')
    group.add_argument("--ExpertsFileNum", default=8  , type=str2int, help='专家文件的数量')
    group.add_argument("--batch_size"    , default=4  , type=str2int, help="Greedy评估batch大小")
    # —————————————— # 实验参数
    group.add_argument("--Occlusion_ModelName", default='None', type=str    , help="屏蔽的模块")
    group.add_argument("--Occlusion_NIdx"     , default=0    , type=str2int, help="屏蔽的层数")
    group.add_argument("--Occlusion_ExpertIdx", default=0    , type=str2int, help="Greedy评估batch大小")

    parser.set_defaults(func = function)