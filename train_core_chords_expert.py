"""
训练针对核心和弦的专家模型
只采样maj或min占比超过90%的片段，让模型充分学习核心和弦

核心和弦定义：maj（quality_id=0）和min（quality_id=1）和弦
"""

import os
import random
import numpy as np
import torch
from collections import defaultdict
from utils.hparams import HParams
import const as C
import networks
from training import (
    load_cqt_and_label, 
    pitch_shift_cqt, 
    shift_lab,
    is_core_chord_segment
)


def is_core_chord(chord_id):
    """
    判断是否为核心和弦
    核心和弦定义：maj(quality_id=0)和min(quality_id=1)和弦
    
    Args:
        chord_id: 和弦ID
    
    Returns:
        bool: 如果是核心和弦返回True
    """
    if chord_id == C.N_CHORDS - 1:
        return False  # N和弦不算核心和弦
    
    quality_id = chord_id // 12
    return quality_id == 0 or quality_id == 1  # quality_id 0或1为核心和弦


def count_core_chord_samples(chord_arrays):
    """
    统计核心和弦（maj和min）的样本数量
    
    Args:
        chord_arrays: 和弦ID数组列表
    
    Returns:
        maj_count: maj和弦（quality_id=0）的样本数量
        min_count: min和弦（quality_id=1）的样本数量
        total_core_count: 核心和弦总样本数量
    """
    maj_count = 0
    min_count = 0
    
    for chord_array in chord_arrays:
        for chord_id in chord_array:
            if chord_id == C.N_CHORDS - 1:
                continue  # 跳过N和弦
            
            quality_id = chord_id // 12
            
            if quality_id == 0:
                maj_count += 1
            elif quality_id == 1:
                min_count += 1
    
    total_core_count = maj_count + min_count
    
    return maj_count, min_count, total_core_count


def TrainBTC_CoreChordsExpert(epoch=50, 
                               savefile="btc_core_chords_expert",
                               fold=1,
                               shift_range=6,
                               core_chord_threshold=0.9):
    """
    训练针对核心和弦的专家模型
    只采样maj或min占比超过阈值的片段
    
    Args:
        epoch: 训练轮数
        savefile: 模型保存文件名前缀
        fold: 交叉验证的fold编号
        shift_range: 音高偏移的范围（默认6，即可以偏移-6到+6个半音）
        core_chord_threshold: 核心和弦占比阈值，默认0.9（90%）
    """
    all_folds = [1, 2, 3, 4, 5]
    exclude_fold = fold
    target_folds = [f for f in all_folds if f != exclude_fold]
    
    print(torch.cuda.is_available())
    print(f"训练核心和弦专家模型，fold={fold}, shift_range={shift_range}")
    print(f"核心和弦占比阈值: {core_chord_threshold * 100}%")
    
    # 第一步：加载所有数据并统计核心和弦样本数量
    print("\n第一步：加载数据并统计核心和弦样本分布...")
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
    
    if len(X) == 0:
        print("错误: 没有找到训练数据！")
        return
    
    sizes = np.array([x.shape[0] for x in X], dtype="int32")
    print(f"成功加载 {len(X)} 个训练样本")
    
    # 统计核心和弦样本分布
    print("\n统计核心和弦样本分布...")
    maj_count, min_count, total_core_count = count_core_chord_samples(T)
    
    print(f"\n核心和弦样本统计:")
    print(f"  maj和弦 (quality_id=0): {maj_count:8d} 个样本")
    print(f"  min和弦 (quality_id=1): {min_count:8d} 个样本")
    print(f"  核心和弦总计:           {total_core_count:8d} 个样本")
    
    # 初始化模型
    device = torch.device("cuda:0")
    config = HParams.load("run_config.yaml")
    rnn = networks.BTC_model(config=config.model).to(device)
    opt = torch.optim.Adam(rnn.parameters(), lr=0.0001)
    
    # 训练循环
    for ep in range(epoch):
        print(f"\n{'='*70}")
        print(f"Epoch {ep+1}/{epoch}")
        print(f"{'='*70}")
        rnn.train()
        sum_loss = 0.0
        
        # 计算训练样本数
        total_frames = np.sum(sizes)
        num_samples = total_frames // C.DECODER_TRAIN_SEQLEN * 24
        print(f"训练样本数: {num_samples}")
        
        # 生成训练批次
        # 策略：一直尝试直到找到足够多batch size数量的核心和弦片段（maj或min占比超过90%）
        batch_count = 0
        for batch_idx in range(0, num_samples, C.DECODER_TRAIN_BATCH):
            xbatch = []
            tbatch = []
            
            batch_size = min(C.DECODER_TRAIN_BATCH, num_samples - batch_idx)
            attempts = 0
            max_attempts = batch_size * 100  # 增加最大尝试次数，确保能找到足够的核心和弦片段
            
            # 一直尝试直到找到足够多batch size数量的核心和弦片段
            while len(xbatch) < batch_size:
                attempts += 1
                
                if attempts > max_attempts:
                    print(f"警告: 尝试了 {max_attempts} 次仍未找到足够的核心和弦片段，"
                          f"当前batch大小: {len(xbatch)}/{batch_size}")
                    # 如果尝试次数过多，使用已找到的样本（即使不够batch_size）
                    if len(xbatch) > 0:
                        break
                    else:
                        # 如果完全没有找到，则跳过这个batch
                        print(f"跳过该batch")
                        break
                
                # 随机选择一个歌曲
                songid = np.random.randint(len(X))
                seq_len = sizes[songid]
                
                # 随机选择一个起始位置
                max_start = seq_len - C.DECODER_TRAIN_SEQLEN - 1
                if max_start <= 0:
                    max_start = 0
                idx = np.random.randint(max_start + 1)
                
                x_snip = X[songid][idx:idx + C.DECODER_TRAIN_SEQLEN, :]
                t_snip = T[songid][idx:idx + C.DECODER_TRAIN_SEQLEN]
                
                # 检查该片段是否为核心和弦片段（maj或min占比超过阈值）
                if not is_core_chord_segment(t_snip, threshold=core_chord_threshold):
                    continue
                
                # 随机进行pitch shift数据增强
                shift = random.randint(-shift_range, shift_range)
                if shift != 0:
                    # 对CQT特征进行pitch shift
                    x_snip = pitch_shift_cqt(x_snip.T, shift).T
                    # 对标签进行pitch shift
                    t_snip = shift_lab(t_snip, shift)
                
                xbatch.append(x_snip)
                tbatch.append(t_snip)
            
            # 如果batch为空，跳过该batch
            if len(xbatch) == 0:
                continue
            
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
            batch_count += 1
        
        print(f"Training loss: {sum_loss:.4f}")
        print(f"成功训练的batch数: {batch_count}")
        temp = savefile + str(fold) + "-" + str(ep)
        torch.save(rnn, temp)
        print(f"保存模型: {temp}")
        print("----------------------------")


def get_quality_name(quality_id):
    """
    根据质量ID获取质量名称
    """
    quality_map = {
        0: 'maj', 1: 'min', 2: 'aug', 3: 'dim', 4: 'sus4', 5: 'sus2',
        6: '7', 7: 'maj7', 8: 'min7', 9: 'minmaj7', 10: 'maj6', 11: 'min6',
        12: 'dim7', 13: 'hdim7'
    }
    return quality_map.get(quality_id, f'unknown_{quality_id}')


if __name__ == "__main__":
    # 示例：训练fold 1的核心和弦专家模型
    TrainBTC_CoreChordsExpert(
        epoch=10,
        savefile="btc_core_chords_expert",
        fold=1,
        shift_range=6,
        core_chord_threshold=0.9  # maj或min占比超过90%的片段
    )
