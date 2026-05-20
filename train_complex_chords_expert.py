"""
训练针对复杂和弦的专家模型
通过过采样策略平衡复杂和弦的样本数量，让模型充分学习复杂和弦

复杂和弦定义：除了maj和min以外的和弦（quality_id >= 2）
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
    count_quality_samples
)


def is_complex_chord(chord_id):
    """
    判断是否为复杂和弦
    复杂和弦定义：除了maj(quality_id=0)和min(quality_id=1)以外的和弦
    
    Args:
        chord_id: 和弦ID
    
    Returns:
        bool: 如果是复杂和弦返回True
    """
    if chord_id == C.N_CHORDS - 1:
        return False  # N和弦不算复杂和弦
    
    quality_id = chord_id // 12
    return quality_id >= 2  # quality_id >= 2 为复杂和弦


def count_complex_chord_samples(chord_arrays):
    """
    统计每个复杂和弦质量（quality）的样本数量，以及maj和弦的样本数量
    
    Args:
        chord_arrays: 和弦ID数组列表
    
    Returns:
        complex_quality_counts: 字典，quality_id -> 样本数量（只包含复杂和弦）
        maj_count: maj和弦（quality_id=0）的样本数量
    """
    complex_quality_counts = {}
    maj_count = 0
    
    for chord_array in chord_arrays:
        for chord_id in chord_array:
            if chord_id == C.N_CHORDS - 1:
                continue  # 跳过N和弦
            
            quality_id = chord_id // 12
            
            if quality_id == 0:
                # 统计maj和弦数量
                maj_count += 1
            elif is_complex_chord(chord_id):
                # 统计复杂和弦数量
                if quality_id not in complex_quality_counts:
                    complex_quality_counts[quality_id] = 0
                complex_quality_counts[quality_id] += 1
    
    return complex_quality_counts, maj_count


def calculate_oversampling_ratios(complex_quality_counts, 
                                   maj_count,
                                   min_samples_threshold=50,
                                   max_oversampling_ratio=5.0,
                                   low_samples_max_ratio=2.0):
    """
    计算每个复杂和弦质量的过采样倍数
    
    策略：
    1. 使用maj和弦的数量作为基准，过采样倍数 = maj_count / current_count
    2. 设置最大过采样倍数上限，避免过拟合
    3. 对于样本量特别少的（< min_samples_threshold），使用更小的过采样倍数
    
    Args:
        complex_quality_counts: 每个复杂和弦质量的样本数量字典
        maj_count: maj和弦（quality_id=0）的样本数量
        min_samples_threshold: 最小样本量阈值，低于此值认为是样本量特别少
        max_oversampling_ratio: 最大过采样倍数（默认5倍）
        low_samples_max_ratio: 样本量特别少的最大过采样倍数（默认2倍）
    
    Returns:
        oversampling_ratios: 字典，quality_id -> 过采样倍数
    """
    oversampling_ratios = {}
    
    if maj_count == 0:
        print("警告: maj和弦数量为0，无法计算过采样倍数")
        return oversampling_ratios
    
    for quality_id, count in complex_quality_counts.items():
        if count == 0:
            oversampling_ratios[quality_id] = 1.0
            continue
        
        # 计算基础过采样倍数：使用maj和弦数量作为分子
        base_ratio = maj_count / count
        
        # 如果样本量特别少，限制过采样倍数
        if count < min_samples_threshold:
            # 样本量特别少时，使用更保守的过采样策略
            ratio = min(base_ratio, low_samples_max_ratio)
        else:
            # 正常样本量，但也要限制最大过采样倍数
            ratio = min(base_ratio, max_oversampling_ratio)
        
        oversampling_ratios[quality_id] = ratio
    
    return oversampling_ratios


def extract_segments_with_complex_chords(feat, lab, seq_len, oversampling_ratios):
    """
    从特征和标签中提取包含复杂和弦的片段，并根据过采样倍数进行重复
    
    Args:
        feat: 特征数组 (time_frames, n_bins)
        lab: 标签数组 (time_frames,)
        seq_len: 片段长度
        oversampling_ratios: 过采样倍数字典
    
    Returns:
        segments: 片段列表 [(feat_segment, lab_segment), ...]
    """
    segments = []
    time_frames = len(lab)
    
    # 统计每个片段中复杂和弦的分布
    for start_idx in range(0, time_frames - seq_len + 1, seq_len // 2):  # 50%重叠
        end_idx = start_idx + seq_len
        if end_idx > time_frames:
            break
        
        feat_segment = feat[start_idx:end_idx, :]
        lab_segment = lab[start_idx:end_idx]
        
        # 统计该片段中各个复杂和弦质量的数量
        segment_complex_counts = defaultdict(int)
        for chord_id in lab_segment:
            if is_complex_chord(chord_id):
                quality_id = chord_id // 12
                segment_complex_counts[quality_id] += 1
        
        # 如果片段中包含复杂和弦，根据过采样倍数决定是否重复
        if len(segment_complex_counts) > 0:
            # 找到该片段中样本数最多的复杂和弦质量
            if segment_complex_counts:
                max_quality = max(segment_complex_counts.items(), key=lambda x: x[1])[0]
                oversampling_ratio = oversampling_ratios.get(max_quality, 1.0)
                
                # 根据过采样倍数决定重复次数
                # 使用概率方式决定是否包含该片段，避免完全重复导致过拟合
                repeat_times = max(1, int(oversampling_ratio))
                if random.random() < (oversampling_ratio - int(oversampling_ratio)):
                    repeat_times += 1
                
                for _ in range(repeat_times):
                    segments.append((feat_segment, lab_segment))
            else:
                segments.append((feat_segment, lab_segment))
        else:
            # 不包含复杂和弦的片段，正常添加一次
            segments.append((feat_segment, lab_segment))
    
    return segments


def TrainBTC_ComplexChordsExpert(epoch=50, 
                                  savefile="btc_complex_chords_expert",
                                  fold=1,
                                  shift_range=6,
                                  min_samples_threshold=50,
                                  max_oversampling_ratio=5.0,
                                  low_samples_max_ratio=2.0,
                                  max_weight=10.0):
    """
    训练针对复杂和弦的专家模型
    通过过采样策略平衡复杂和弦的样本数量，并在损失函数中为复杂和弦分配权重
    
    Args:
        epoch: 训练轮数
        savefile: 模型保存文件名前缀
        fold: 交叉验证的fold编号
        shift_range: 音高偏移的范围（默认6，即可以偏移-6到+6个半音）
        min_samples_threshold: 最小样本量阈值，低于此值认为是样本量特别少（默认50）
        max_oversampling_ratio: 最大过采样倍数（默认5.0）
        low_samples_max_ratio: 样本量特别少的最大过采样倍数（默认2.0）
        max_weight: 损失函数权重上限，默认10.0（权重 = maj_count / quality_count，上限为max_weight）
    """
    all_folds = [1, 2, 3, 4, 5]
    exclude_fold = fold
    target_folds = [f for f in all_folds if f != exclude_fold]
    
    print(torch.cuda.is_available())
    print(f"训练复杂和弦专家模型，fold={fold}, shift_range={shift_range}")
    print(f"过采样参数: min_samples_threshold={min_samples_threshold}, "
          f"max_oversampling_ratio={max_oversampling_ratio}, "
          f"low_samples_max_ratio={low_samples_max_ratio}")
    print(f"损失函数权重参数: max_weight={max_weight}")
    
    # 第一步：加载所有数据并统计复杂和弦样本数量
    print("\n第一步：加载数据并统计复杂和弦样本分布...")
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
    
    # 统计复杂和弦样本分布和maj和弦数量
    print("\n统计和弦质量样本分布...")
    complex_quality_counts, maj_count = count_complex_chord_samples(T)
    
    print(f"\nmaj和弦样本数: {maj_count:8d}")
    print(f"\n复杂和弦质量样本统计:")
    for quality_id in sorted(complex_quality_counts.keys()):
        count = complex_quality_counts[quality_id]
        quality_name = get_quality_name(quality_id)
        print(f"  {quality_name:10s} (quality_id={quality_id:2d}): {count:8d} 个样本")
    
    # 计算过采样倍数（使用maj和弦数量作为基准）
    print("\n计算过采样倍数（以maj和弦数量为基准）...")
    oversampling_ratios = calculate_oversampling_ratios(
        complex_quality_counts,
        maj_count,
        min_samples_threshold=min_samples_threshold,
        max_oversampling_ratio=max_oversampling_ratio,
        low_samples_max_ratio=low_samples_max_ratio
    )
    
    print(f"\n过采样倍数:")
    for quality_id in sorted(oversampling_ratios.keys()):
        ratio = oversampling_ratios[quality_id]
        quality_name = get_quality_name(quality_id)
        count = complex_quality_counts[quality_id]
        print(f"  {quality_name:10s} (quality_id={quality_id:2d}): "
              f"样本数={count:6d}, 过采样倍数={ratio:.2f}x")
    
    # 计算损失函数权重
    print(f"\n损失函数权重（maj_count={maj_count}）:")
    quality_weights = {}
    for quality_id in sorted(complex_quality_counts.keys()):
        count = complex_quality_counts[quality_id]
        if count > 0:
            weight = min(maj_count / count, max_weight)
            quality_weights[quality_id] = weight
            quality_name = get_quality_name(quality_id)
            print(f"  {quality_name:10s} (quality_id={quality_id:2d}): "
                  f"样本数={count:6d}, 权重={weight:.2f}")
    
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
        
        # 计算训练样本数（考虑过采样）
        total_frames = np.sum(sizes)
        num_samples = total_frames // C.DECODER_TRAIN_SEQLEN * 48
        print(f"训练样本数: {num_samples}")
        
        # 生成训练批次
        # 策略：一直尝试直到找到足够多batch size数量的复杂和弦样本
        for batch_idx in range(0, num_samples, C.DECODER_TRAIN_BATCH):
            xbatch = []
            tbatch = []
            
            batch_size = min(C.DECODER_TRAIN_BATCH, num_samples - batch_idx)
            attempts = 0
            max_attempts = batch_size * 100  # 增加最大尝试次数，确保能找到足够的复杂和弦样本
            
            # 一直尝试直到找到足够多batch size数量的复杂和弦样本
            while len(xbatch) < batch_size:
                attempts += 1
                
                if attempts > max_attempts:
                    print(f"警告: 尝试了 {max_attempts} 次仍未找到足够的复杂和弦样本，"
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
                
                # 检查该片段是否包含复杂和弦（必须包含复杂和弦）
                has_complex = False
                max_quality_in_snippet = None
                
                for chord_id in t_snip:
                    if is_complex_chord(chord_id):
                        has_complex = True
                        quality_id = chord_id // 12
                        if max_quality_in_snippet is None or \
                           complex_quality_counts.get(quality_id, 0) > \
                           complex_quality_counts.get(max_quality_in_snippet, 0):
                            max_quality_in_snippet = quality_id
                        break
                
                # 只使用包含复杂和弦的样本
                if not has_complex or max_quality_in_snippet is None:
                    continue
                
                # 根据过采样策略决定是否使用该样本
                oversampling_ratio = oversampling_ratios.get(max_quality_in_snippet, 1.0)
                # 使用概率方式决定是否包含该样本
                # 过采样倍数越高，被选中的概率越大
                prob = min(1.0, oversampling_ratio / max_oversampling_ratio)
                if random.random() > prob:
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
            
            # 前向传播，获取logits
            # 需要从模型的中间层获取logits，而不是prediction
            # 先获取self_attn_output
            self_attn_output, weights_list = rnn.self_attn_layers(xbatch.float())
            
            # 从output_layer获取logits（在softmax之前）
            logits = rnn.output_layer.output_projection(self_attn_output)
            
            # 计算加权损失（为复杂和弦分配权重）
            loss = compute_weighted_loss_for_complex_chords(
                logits, tbatch, complex_quality_counts, maj_count, max_weight=max_weight
            )
            
            loss.backward()
            opt.step()
            
            sum_loss += loss.data
        
        print(f"Training loss: {sum_loss:.4f}")
        temp = savefile + str(fold) + "-" + str(ep)
        torch.save(rnn, temp)
        print(f"保存模型: {temp}")
        print("----------------------------")


def compute_weighted_loss_for_complex_chords(pred, labels, complex_quality_counts, maj_count, max_weight=10.0):
    """
    计算加权损失，为复杂和弦分配权重
    
    权重计算：weight = maj_count / quality_count，上限为max_weight
    只对复杂和弦（quality_id >= 2）应用权重
    
    Args:
        pred: 模型预测输出logits (batch_size, seq_len, num_chords)
        labels: 真实标签 (batch_size, seq_len)
        complex_quality_counts: 每个复杂和弦质量的样本数量字典
        maj_count: maj和弦的样本数量
        max_weight: 最大权重上限，默认10.0
    
    Returns:
        weighted_loss: 加权后的损失
    """
    import torch.nn.functional as F
    
    # 确保pred是Float类型的logits
    if pred.dtype == torch.long:
        raise ValueError("pred应该是logits（Float类型），而不是预测ID（Long类型）")
    
    # 计算基础交叉熵损失（每个样本）
    logits = pred.float()  # 确保是Float类型 (batch_size, seq_len, num_chords)
    log_probs = F.log_softmax(logits, dim=-1)
    
    # 将labels和log_probs展平
    labels_flat = labels.view(-1).long()  # (batch_size * seq_len,) 确保是Long类型
    log_probs_flat = log_probs.view(-1, log_probs.size(-1))  # (batch_size * seq_len, num_chords)
    
    # 计算每个样本的基础损失
    base_losses = F.nll_loss(log_probs_flat, labels_flat, reduction='none')  # (batch_size * seq_len,)
    
    # 计算每个样本的权重
    weights = torch.ones_like(base_losses)
    
    # 计算每个复杂和弦质量的权重
    quality_weights = {}
    for quality_id, count in complex_quality_counts.items():
        if count > 0:
            # 权重 = maj_count / quality_count，上限为max_weight
            weight = min(maj_count / count, max_weight)
            quality_weights[quality_id] = weight
    
    # 为每个样本分配权重
    for i, label in enumerate(labels_flat):
        if label.item() == C.N_CHORDS - 1:
            # N和弦的权重为1
            weights[i] = 1.0
        else:
            quality_id = label.item() // 12
            
            # 只对复杂和弦（quality_id >= 2）应用权重
            if quality_id >= 2 and quality_id in quality_weights:
                weights[i] = quality_weights[quality_id]
            else:
                # 非复杂和弦（maj和min）的权重为1
                weights[i] = 1.0
    
    # 应用权重并计算平均损失
    weighted_loss = (weights * base_losses).mean()
    
    return weighted_loss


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
    # 示例：训练fold 1的复杂和弦专家模型
    TrainBTC_ComplexChordsExpert(
        epoch=15,
        savefile="btc_complex_chords_expert",
        fold=1,
        shift_range=6,
        min_samples_threshold=500,      # 样本量少于50的认为是特别少的
        max_oversampling_ratio=60.0,     # 最大过采样10倍
        low_samples_max_ratio=60.0,      # 样本量特别少的最大过采样20倍
        max_weight=20.0                  # 损失函数权重上限
    )

