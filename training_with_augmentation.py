"""
训练脚本，支持在训练过程中进行pitch shift数据增强

功能：
1. 从fold下的spec目录加载已生成的CQT特征
2. 加载和弦标签
3. 在训练过程中随机选择一批训练数据进行pitch shift数据增强
4. 增强CQT特征和和弦标签（保持和弦质量不变，根音偏移）
"""

import os.path
import random
import numpy as np
import torch
import librosa
from librosa.core import cqt
from librosa.util import find_files
from utils.hparams import HParams
from utils import pytorch_utils
import const as C
import networks
import voc

def PreprocessSpec(x):
    """预处理频谱特征"""
    x_log = np.log(np.maximum(x, 0.00001))
    return (x_log - np.mean(x_log)) / np.var(x_log)

def LoadLabelArr(labfile, hop_size=C.hop_size):
    """加载标签文件，使用voc中的映射规则将和弦标签转换为ID"""
    f = open(labfile, encoding='utf-8')
    line = f.readline()
    labarr = np.zeros(800 * C.SR // hop_size, dtype="int32")
    ed = 0
    while line != "" and line.isspace() == False:
        items = line.split()
        if len(items) >= 3:
            st = int(round(float(items[0]) * C.SR / hop_size))
            ed = int(round(float(items[1]) * C.SR / hop_size))
            lab = voc.GetChordIDSign(items[2])
            labarr[st:ed] = lab
        line = f.readline()
    f.close()
    return labarr[:ed] if ed > 0 else labarr

def shift_lab(lab, shift):
    """
    对和弦标签进行pitch shift
    保持和弦质量（quality_id）不变，只改变根音（semitone）
    
    Args:
        lab: 和弦ID数组
        shift: 音高偏移量（半音数，可以为正或负）
    
    Returns:
        newlab: 偏移后的和弦ID数组
    """
    newlab = np.array(lab)
    for i in range(len(lab)):
        if lab[i] == C.N_CHORDS - 1:
            # N和弦保持不变
            newlab[i] = lab[i]
            continue
        
        # 提取根音
        temp = lab[i] % 12
        
        # 根据shift_lab的原始实现逻辑
        if shift < 0 and lab[i] < abs(shift):
            newlab[i] = 12 + lab[i] + shift
        elif lab[i] < 168:
            # 保持quality_id不变，只改变根音
            newlab[i] = (lab[i] + shift) % 12 + lab[i] - temp
        else:
            newlab[i] = C.N_CHORDS - 1  # N和弦
    
    return newlab

def pitch_shift_cqt(feat, shift):
    """
    对CQT特征进行pitch shift
    通过循环移位实现
    
    Args:
        feat: CQT特征 (n_bins, time_frames)
        shift: 音高偏移量（半音数）
    
    Returns:
        shifted_feat: 偏移后的CQT特征
    """
    # CQT特征按半音组织，每个半音对应一个bin
    # 通过循环移位实现pitch shift
    if shift == 0:
        return feat
    
    # 计算需要移位的bin数
    # bins_per_octave = 24，所以每个半音对应 24/12 = 2个bin
    bins_per_semitone = C.bins_per_octave // 12
    shift_bins = shift * bins_per_semitone
    
    # 循环移位
    shifted_feat = np.roll(feat, shift_bins, axis=0)
    
    return shifted_feat

def load_cqt_and_label(spec_path, lab_path):
    """
    加载已生成的CQT特征和标签
    
    Args:
        spec_path: CQT特征文件路径（.npy文件）
        lab_path: 标签文件路径
    
    Returns:
        feat: CQT特征 (time_frames, n_bins)
        lab: 和弦标签数组
    """
    # 加载CQT特征
    feat = np.load(spec_path)
    
    # 加载标签
    lab = LoadLabelArr(lab_path)
    
    # 确保长度一致
    minsz = min(feat.shape[0], lab.shape[0])
    feat = feat[:minsz, :]
    lab = lab[:minsz]
    
    return feat, lab

def TrainBTC_WithAugmentation(epoch=50, savefile="", fold=1, augment_prob=0.5, shift_range=6):
    """
    训练BTC模型，支持在训练过程中进行pitch shift数据增强
    
    Args:
        epoch: 训练轮数
        savefile: 模型保存文件名前缀
        fold: 交叉验证的fold编号
        augment_prob: 数据增强的概率（默认0.5，即50%的数据进行增强）
        shift_range: 音高偏移的范围（默认6，即可以偏移-6到+6个半音）
    """
    all_folds = [1, 2, 3, 4, 5]
    exclude_fold = fold
    target_folds = [f for f in all_folds if f != exclude_fold]

    print(torch.cuda.is_available())
    print(f"训练模型（支持pitch shift数据增强），fold={fold}, augment_prob={augment_prob}, shift_range={shift_range}")

    # 加载训练数据
    X = []
    T = []
    
    for fold_num in target_folds:
        fold_name = f"fold_{fold_num}"
        spec_path = os.path.join("Datas/train", fold_name, "cqt")
        lab_path = os.path.join("Datas/train", fold_name, "chordlab")
        
        if not os.path.exists(spec_path):
            print(f"警告: CQT特征目录不存在: {spec_path}")
            continue
        
        if not os.path.exists(lab_path):
            print(f"警告: 标签目录不存在: {lab_path}")
            continue
        
        spec_filelist = [f for f in os.listdir(spec_path) if f.endswith('.npy')]
        lab_filelist = [f for f in os.listdir(lab_path) if f.endswith('.lab')]
        
        # 匹配CQT特征文件和标签文件
        for spec_file in spec_filelist:
            spec_name = os.path.splitext(spec_file)[0]
            lab_file = None
            for lf in lab_filelist:
                if os.path.splitext(lf)[0] == spec_name:
                    lab_file = lf
                    break
            
            if lab_file is None:
                print(f"警告: 未找到对应的标签文件: {spec_file}")
                continue
            
            spec_file_path = os.path.join(spec_path, spec_file)
            lab_file_path = os.path.join(lab_path, lab_file)
            
            try:
                # 加载CQT特征和标签
                feat, lab = load_cqt_and_label(spec_file_path, lab_file_path)
                X.append(feat)
                T.append(lab)
                print(f"加载: {spec_file}, 特征形状: {feat.shape}, 标签长度: {len(lab)}")
            except Exception as e:
                print(f"处理文件 {spec_file} 时出错: {e}")
                continue
    sizes = np.array([x.shape[0] for x in X], dtype="int32")
    print(f"成功加载 {len(X)} 个训练样本")


    if len(X) == 0:
        print("错误: 没有找到训练数据！")
        return

    # 初始化模型
    device = torch.device("cuda:0")
    config = HParams.load("run_config.yaml")
    rnn = networks.BTC_model(config=config.model).to(device)
    opt = torch.optim.Adam(rnn.parameters(), lr=0.0001)

    for ep in range(epoch):
        print(f"Epoch {ep+1}/{epoch}")
        rnn.train()
        sum_loss = 0.0
        rand_songid = np.random.randint(len(X),size=np.sum(sizes) // C.DECODER_TRAIN_SEQLEN * 24)
        print(rand_songid.size)
        rand_songid = np.array(rand_songid)

        for i in range(0, rand_songid.size, C.DECODER_TRAIN_BATCH):
            xbatch = []
            tbatch = []
            
            for songid in rand_songid[i:i + C.DECODER_TRAIN_BATCH]:
                seq_len = sizes[songid]
                idx = np.random.randint(seq_len - C.DECODER_TRAIN_SEQLEN - 1)
                x_snip = X[songid][idx:idx + C.DECODER_TRAIN_SEQLEN, :]
                t_snip = T[songid][idx:idx + C.DECODER_TRAIN_SEQLEN]
                # 随机决定是否进行数据增强

                    # 随机选择偏移量
                shift = random.randint(-shift_range, shift_range)
                if shift != 0:
                    # 对CQT特征进行pitch shift
                    x_snip = pitch_shift_cqt(x_snip.T, shift).T  # 转置以匹配(n_bins, time_frames)
                    # 对标签进行pitch shift
                    t_snip = shift_lab(t_snip, shift)
                
                xbatch.append(x_snip)
                tbatch.append(t_snip)

            xbatch = np.array(xbatch)
            tbatch = np.array(tbatch)
            xbatch = torch.from_numpy(xbatch)
            tbatch = torch.from_numpy(tbatch)
            xbatch.requires_grad = True

            xbatch = xbatch.to(device)
            tbatch = tbatch.to(device)

            opt.zero_grad()
            pred, loss, weights_list, second = rnn(xbatch.float(), tbatch.long())
            loss.backward()
            opt.step()

            sum_loss += loss.data

        print("training loss:" + str(sum_loss))
        temp = savefile + str(fold) + "-" + str(ep)
        torch.save(rnn, temp)


        print("----------------------------")

if __name__ == "__main__":
    # 示例：训练fold 1的模型
    TrainBTC_WithAugmentation(
        epoch=15,
        savefile="btc_with_augmentation",
        fold=1,
        augment_prob=1,  # 50%的数据进行增强
        shift_range=6      # 偏移范围：-6到+6个半音
    )

