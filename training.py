import os.path
import random
import numpy
from utils.hparams import HParams
import numpy as np
import torch
from utils import pytorch_utils
from librosa.util import find_files
import const as C
import networks
import os
from numpy.random import seed


def PreprocessSpec(x):
    x_log = np.log(np.maximum(x, 0.00001))
    return (x_log - np.mean(x_log)) / np.var(x_log)

def LoadLabelArr(labfile, hop_size=C.hop_size):
    """加载标签文件，使用voc中的映射规则将和弦标签转换为ID"""
    import voc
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

def is_core_chord_segment(chord_array, threshold=0.9):
    """
    检查一个片段中major和minor和弦的占比是否超过阈值（默认90%）

    Args:
        chord_array: 和弦ID数组
        threshold: 阈值，默认0.9（90%）

    Returns:
        bool: 如果major和minor和弦占比超过阈值，返回True
    """
    if len(chord_array) == 0:
        return False

    # 统计major和minor和弦的数量
    # quality_id 0 = maj, quality_id 1 = min
    # chord_id = quality_id * 12 + semitone
    core_chord_count = 0
    total_count = 0

    for chord_id in chord_array:
        # 跳过N和弦（C.N_CHORDS - 1）
        if chord_id == C.N_CHORDS - 1:
            continue

        total_count += 1
        quality_id = chord_id // 12
        # quality_id 0 = maj, quality_id 1 = min
        if quality_id == 0 or quality_id == 1:
            core_chord_count += 1

    if total_count == 0:
        return False

    core_chord_ratio = core_chord_count / total_count
    return core_chord_ratio >= threshold


def TrainBTC(epoch=50, savefile="", fold=1, shift_range=6):
    """
    训练BTC模型，支持在训练过程中进行pitch shift数据增强
    
    Args:
        epoch: 训练轮数
        savefile: 模型保存文件名前缀
        fold: 交叉验证的fold编号
        shift_range: 音高偏移的范围（默认6，即可以偏移-6到+6个半音）
    """
    all_folds = [1, 2, 3, 4, 5]
    exclude_fold = fold
    target_folds = [f for f in all_folds if f != exclude_fold]

    print(torch.cuda.is_available())
    print(f"训练模型（支持pitch shift数据增强），fold={fold}, shift_range={shift_range}")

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
        rand_songid = np.random.randint(len(X), size=np.sum(sizes) // C.DECODER_TRAIN_SEQLEN * 24)
        print(f"训练样本数: {rand_songid.size}")
        rand_songid = np.array(rand_songid)

        for i in range(0, rand_songid.size, C.DECODER_TRAIN_BATCH):
            xbatch = []
            tbatch = []
            
            for songid in rand_songid[i:i + C.DECODER_TRAIN_BATCH]:
                seq_len = sizes[songid]
                idx = np.random.randint(seq_len - C.DECODER_TRAIN_SEQLEN - 1)
                x_snip = X[songid][idx:idx + C.DECODER_TRAIN_SEQLEN, :]
                t_snip = T[songid][idx:idx + C.DECODER_TRAIN_SEQLEN]
                
                # 随机进行pitch shift数据增强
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
        print(f"保存模型: {temp}")

        print("----------------------------")


def TrainBTC_CoreChordsExpert(epoch=50, savefile="", fold=1, core_chord_threshold=0.9, shift_range=6):
    """
    训练专门针对核心和弦（major和minor）的专家模型
    只选择major和minor和弦占比超过阈值的片段进行训练

    Args:
        epoch: 训练轮数
        savefile: 模型保存文件名前缀
        fold: 交叉验证的fold编号
        core_chord_threshold: 核心和弦占比阈值，默认0.9（90%）
        shift_range: 音高偏移的范围（默认6，即可以偏移-6到+6个半音）
    """
    all_folds = [1, 2, 3, 4, 5]
    exclude_fold = fold
    target_folds = [f for f in all_folds if f != exclude_fold]

    print(torch.cuda.is_available())
    print(f"训练核心和弦专家模型，核心和弦占比阈值: {core_chord_threshold * 100}%, shift_range={shift_range}")

    X = []
    T = []
    total_segments = 0
    selected_segments = 0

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
                
                # 检查该片段是否满足核心和弦占比要求
                total_segments += 1
                
                if is_core_chord_segment(lab, threshold=core_chord_threshold):
                    X.append(feat)
                    T.append(lab)
                    selected_segments += 1
                    print(f"加载: {spec_file}, 特征形状: {feat.shape}, 标签长度: {len(lab)}")
            except Exception as e:
                print(f"处理文件 {spec_file} 时出错: {e}")
                continue

    print(f"总片段数: {total_segments}, 选中片段数: {selected_segments} ({selected_segments / total_segments * 100:.2f}%)")

    if len(X) == 0:
        print("警告: 没有找到满足条件的训练片段！")
        return

    sizes = np.array([x.shape[0] for x in X], dtype="int32")
    print(f"成功加载 {len(X)} 个训练样本")

    device = torch.device("cuda:0")
    config = HParams.load("run_config.yaml")
    rnn = networks.BTC_model(config=config.model).to(device)
    opt = torch.optim.Adam(rnn.parameters(), lr=0.0001)

    for ep in range(epoch):
        print(f"Epoch {ep+1}/{epoch}")
        rnn.train()
        sum_loss = 0.0
        rand_songid = np.random.randint(len(X), size=np.sum(sizes) // C.DECODER_TRAIN_SEQLEN * 8)
        print(f"训练样本数: {rand_songid.size}")
        rand_songid = np.array(rand_songid)

        for i in range(0, rand_songid.size, C.DECODER_TRAIN_BATCH):
            xbatch = []
            tbatch = []
            
            for songid in rand_songid[i:i + C.DECODER_TRAIN_BATCH]:
                seq_len = sizes[songid]
                idx = np.random.randint(seq_len - C.DECODER_TRAIN_SEQLEN - 1)
                x_snip = X[songid][idx:idx + C.DECODER_TRAIN_SEQLEN, :]
                t_snip = T[songid][idx:idx + C.DECODER_TRAIN_SEQLEN]
                
                # 随机进行pitch shift数据增强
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
        print(f"保存模型: {temp}")

        print("----------------------------")


def count_quality_samples(chord_arrays):
    """
    统计每个和弦质量（quality）的样本数量

    Args:
        chord_arrays: 和弦ID数组列表

    Returns:
        quality_counts: 字典，quality_id -> 样本数量
        q_max: 样本数最多的quality_id
        C_q_max: q_max的样本数量
    """
    quality_counts = {}

    for chord_array in chord_arrays:
        for chord_id in chord_array:
            # 跳过N和弦
            if chord_id == C.N_CHORDS - 1:
                continue

            quality_id = chord_id // 12
            if quality_id not in quality_counts:
                quality_counts[quality_id] = 0
            quality_counts[quality_id] += 1

    # 找到样本数最多的quality
    if len(quality_counts) == 0:
        return {}, None, 0

    q_max = max(quality_counts.items(), key=lambda x: x[1])[0]
    C_q_max = quality_counts[q_max]

    return quality_counts, q_max, C_q_max


def compute_weighted_loss(pred, labels, quality_counts, q_max, C_q_max, current_epoch, total_epochs, gamma=1.0):
    """
    计算加权损失，实现课程学习策略
    
    Loss(x_i) = (C_q_max / C_q)^(γ*(e-1)/(E-1)) × H(y_i, p(y|x_i;θ))
    
    Args:
        pred: 模型预测输出 (batch_size, seq_len, num_chords) 或 (batch_size, seq_len) 如果是预测ID
        labels: 真实标签 (batch_size, seq_len)
        quality_counts: 每个quality的样本数量字典
        q_max: 样本数最多的quality_id
        C_q_max: q_max的样本数量
        current_epoch: 当前训练轮数（从1开始）
        total_epochs: 总训练轮数
        gamma: 超参数，控制权重增长速度，默认1.0
    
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

    # 计算权重指数：γ * (e-1) / (E-1)
    if total_epochs > 1:
        weight_exponent = gamma * (current_epoch - 1) / (total_epochs - 1)
    else:
        weight_exponent = 0.0

    # 为每个样本计算权重
    weights = torch.ones_like(base_losses)

    for i, label in enumerate(labels_flat):
        if label.item() == C.N_CHORDS - 1:
            # N和弦的权重为1
            weights[i] = 1.0
        else:
            quality_id = label.item() // 12
            C_q = quality_counts.get(quality_id, 1)

            # 计算权重：(C_q_max / C_q)^(γ*(e-1)/(E-1))
            if C_q > 0:
                weight = (C_q_max / C_q) ** weight_exponent
                weights[i] = weight
            else:
                weights[i] = 1.0

    # 应用权重并计算平均损失
    weighted_loss = (weights * base_losses).mean()

    return weighted_loss


def TrainBTC_ExtendedChordsExpert(epoch=15, savefile="", fold=1, gamma=0.4, shift_range=6):
    """
    训练专门针对扩展和弦的专家模型，使用课程学习策略

    根据论文实现：
    - 早期训练阶段：模型充分学习核心和弦特征
    - 随着训练进行：逐渐增加扩展和弦的权重
    - 使用加权损失函数：Loss(x_i) = (C_q_max / C_q)^(γ*(e-1)/(E-1)) × H(y_i, p(y|x_i;θ))

    Args:
        epoch: 训练轮数
        savefile: 模型保存文件名前缀
        fold: 交叉验证的fold编号
        gamma: 超参数，控制权重增长速度，默认0.3
        shift_range: 音高偏移的范围（默认6，即可以偏移-6到+6个半音）
    """
    all_folds = [1, 2, 3, 4, 5]
    exclude_fold = fold
    target_folds = [f for f in all_folds if f != exclude_fold]

    print(torch.cuda.is_available())
    print(f"训练扩展和弦专家模型（课程学习策略），gamma={gamma}, shift_range={shift_range}")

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
            print(spec_file)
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

    # 统计每个quality的样本数量
    print("统计每个和弦质量的样本数量...")
    quality_counts, q_max, C_q_max = count_quality_samples(T)

    print(f"和弦质量统计:")
    for quality_id in sorted(quality_counts.keys()):
        count = quality_counts[quality_id]
        quality_name = "maj" if quality_id == 0 else "min" if quality_id == 1 else f"quality_{quality_id}"
        print(f"  {quality_name} (quality_id={quality_id}): {count} 个样本")
    print(f"样本数最多的质量: quality_id={q_max}, 样本数={C_q_max}")

    device = torch.device("cuda:0")
    config = HParams.load("run_config.yaml")
    rnn = networks.BTC_model(config=config.model).to(device)
    opt = torch.optim.Adam(rnn.parameters(), lr=0.0001)

    for ep in range(1, epoch + 1):  # 从1开始，到epoch结束
        print(f"Epoch {ep}/{epoch}")
        rnn.train()
        sum_loss = 0.0
        rand_songid = np.random.randint(len(X), size=np.sum(sizes) // C.DECODER_TRAIN_SEQLEN * 8)
        print(f"训练样本数: {rand_songid.size}")
        rand_songid = np.array(rand_songid)

        for i in range(0, rand_songid.size, C.DECODER_TRAIN_BATCH):
            xbatch = []
            tbatch = []
            
            for songid in rand_songid[i:i + C.DECODER_TRAIN_BATCH]:
                seq_len = sizes[songid]
                idx = np.random.randint(seq_len - C.DECODER_TRAIN_SEQLEN - 1)
                x_snip = X[songid][idx:idx + C.DECODER_TRAIN_SEQLEN, :]
                t_snip = T[songid][idx:idx + C.DECODER_TRAIN_SEQLEN]
                
                # 随机进行pitch shift数据增强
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

            # 前向传播，获取logits
            # 需要从模型的中间层获取logits，而不是prediction
            # 先获取self_attn_output
            self_attn_output, weights_list = rnn.self_attn_layers(xbatch.float())
            
            # 从output_layer获取logits（在softmax之前）
            logits = rnn.output_layer.output_projection(self_attn_output)
            
            # 计算加权损失（课程学习策略）
            loss = compute_weighted_loss(
                logits, tbatch, quality_counts, q_max, C_q_max,
                current_epoch=ep, total_epochs=epoch, gamma=gamma
            )

            loss.backward()
            opt.step()

            sum_loss += loss.data

        print("training loss:" + str(sum_loss))
        temp = savefile + str(fold) + "-" + str(ep)
        torch.save(rnn, temp)
        print(f"保存模型: {temp}")

        print("----------------------------")

if __name__ == "__main__":
    # 示例：训练fold 1的模型
    # TrainBTC_ExtendedChordsExpert(
    #     epoch=10,
    #     savefile="model/BTC_CL",
    #     fold=1,
    #     gamma=0.4# 权重增长速度参数，可根据需要调整
    # )
    TrainBTC(epoch=20, savefile="model/BTC_baseline", fold=1, shift_range=6)