"""
实现 EvenChanceTraining 算法
确保每个和弦类别都有相同的机会被训练
"""

import os
import random
import numpy as np
import torch
from collections import defaultdict, OrderedDict
from utils.hparams import HParams
import const as C
import networks
from training import (
    load_cqt_and_label, 
    pitch_shift_cqt, 
    shift_lab
)


class BalancedOrderedDict:
    """
    平衡的有序字典，按类别组织片段索引
    
    每个类别包含该类的所有片段索引列表（sample_idx, segment_start_idx）
    基于片段而不是整个样本来分配类别，确保每个类别都有足够的训练样本
    """
    def __init__(self, labels, sizes, nclass, seq_len):
        """
        Args:
            labels: 标签数组列表，每个元素是一个样本的标签数组
            sizes: 每个样本的长度数组
            nclass: 类别数量
            seq_len: 片段长度
        """
        self.nclass = nclass
        self.seq_len = seq_len
        self.class_dict = OrderedDict()
        
        # 初始化每个类别的列表
        for c in range(nclass):
            self.class_dict[c] = []
        
        # 遍历所有样本，提取片段并按类别组织
        print("提取片段并按类别组织...")
        total_segments = 0
        
        for sample_idx, label_array in enumerate(labels):
            sample_len = sizes[sample_idx]
            
            # 从样本中提取所有可能的片段（有重叠）
            # 使用步长为 seq_len // 2 来提取片段，确保覆盖所有位置
            step = seq_len // 2
            for start_idx in range(0, sample_len - seq_len + 1, step):
                end_idx = start_idx + seq_len
                if end_idx > sample_len:
                    break
                
                # 获取该片段的标签
                segment_labels = label_array[start_idx:end_idx]
                
                # 统计该片段中各个类别的帧数
                class_counts = defaultdict(int)
                for chord_id in segment_labels:
                    if chord_id != C.N_CHORDS - 1:  # 跳过N和弦
                        class_counts[chord_id] += 1
                
                # 找到该片段中占比最多的类别
                if len(class_counts) > 0:
                    dominant_class = max(class_counts.items(), key=lambda x: x[1])[0]
                    # 将片段索引添加到对应类别 (sample_idx, start_idx)
                    self.class_dict[dominant_class].append((sample_idx, start_idx))
                    total_segments += 1
        
        # 打印统计信息
        print(f"\nBalancedOrderedDict 统计（基于片段）:")
        print(f"总片段数: {total_segments}")
        for c in range(nclass):
            count = len(self.class_dict[c])
            if count > 0:
                print(f"  类别 {c}: {count} 个片段")
    
    def __getitem__(self, class_idx):
        """
        获取指定类别的片段索引列表
        
        Args:
            class_idx: 类别索引
        
        Returns:
            list: 该类别的片段索引列表，每个元素为 (sample_idx, start_idx)
        """
        return self.class_dict.get(class_idx, [])
    
    def __len__(self):
        """返回类别数量"""
        return self.nclass


def TrainBTC_EvenChance(epoch=50, 
                        savefile="btc_even_chance",
                        fold=1,
                        shift_range=6,
                        nclass=None,
                        early_stopping=False,
                        max_iterations=None):
    """
    使用 EvenChanceTraining 算法训练模型
    
    Algorithm 1 EvenChanceTraining:
    Require: training data set - (X, y); number of chord classes - nclass; early stopping flag - es.
    od = BalancedOrderedDict(y, nclass)
    iter = 0
    while not early-stopping do
        if mod(iter, nclass) is 0 then
            coidx = random shuffle(0:nclass-1)
        tclist = od(coidx[mod(iter, nclass)])
        draw a random item e from tclist
        update network with (X, y)[e]
        iter++
    
    Args:
        epoch: 训练轮数（用于保存模型）
        savefile: 模型保存文件名前缀
        fold: 交叉验证的fold编号
        shift_range: 音高偏移的范围（默认6，即可以偏移-6到+6个半音）
        nclass: 和弦类别数量，如果为None则使用C.N_CHORDS
        early_stopping: 早停标志（当前未实现，可以扩展）
        max_iterations: 最大迭代次数，如果为None则根据数据量自动计算
    """
    all_folds = [1, 2, 3, 4, 5]
    exclude_fold = fold
    target_folds = [f for f in all_folds if f != exclude_fold]
    
    print(torch.cuda.is_available())
    print(f"训练模型（EvenChanceTraining算法），fold={fold}, shift_range={shift_range}")
    
    # 设置类别数量
    if nclass is None:
        nclass = C.N_CHORDS
    
    print(f"和弦类别数量: {nclass}")
    
    # 加载训练数据
    print("\n加载训练数据...")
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
    
    # 创建 BalancedOrderedDict（基于片段）
    print("\n创建 BalancedOrderedDict（基于片段）...")
    od = BalancedOrderedDict(T, sizes, nclass, C.DECODER_TRAIN_SEQLEN)
    
    # 初始化模型
    device = torch.device("cuda:0")
    config = HParams.load("run_config.yaml")
    rnn = networks.BTC_model(config=config.model).to(device)
    opt = torch.optim.Adam(rnn.parameters(), lr=0.0001)
    
    # 计算最大迭代次数
    if max_iterations is None:
        total_frames = np.sum(sizes)
        max_iterations = total_frames // C.DECODER_TRAIN_SEQLEN * 24
    
    print(f"最大迭代次数: {max_iterations}")
    
    # 训练循环 - EvenChanceTraining 算法
    iter_count = 0
    coidx = list(range(nclass))  # 类别索引列表
    random.shuffle(coidx)  # 初始打乱
    
    # 按epoch组织训练
    for ep in range(epoch):
        print(f"\n{'='*70}")
        print(f"Epoch {ep+1}/{epoch}")
        print(f"{'='*70}")
        rnn.train()
        sum_loss = 0.0
        epoch_iterations = 0
        
        # 每个epoch的迭代次数
        epoch_max_iter = max_iterations // epoch
        
        while epoch_iterations < epoch_max_iter and not early_stopping:
            # Algorithm: if mod(iter, nclass) is 0 then coidx = random shuffle(0:nclass-1)
            if iter_count % nclass == 0:
                coidx = list(range(nclass))
                random.shuffle(coidx)
            
            # Algorithm: tclist = od(coidx[mod(iter, nclass)])
            class_idx = coidx[iter_count % nclass]
            tclist = od[class_idx]
            
            # 如果该类别的片段列表为空，跳过
            if len(tclist) == 0:
                iter_count += 1
                continue
            
            # Algorithm: draw a random item e from tclist
            # e 现在是 (sample_idx, start_idx) 元组
            e_sample_idx, e_start_idx = random.choice(tclist)
            
            # 直接使用片段索引获取片段
            x_snip = X[e_sample_idx][e_start_idx:e_start_idx + C.DECODER_TRAIN_SEQLEN, :]
            t_snip = T[e_sample_idx][e_start_idx:e_start_idx + C.DECODER_TRAIN_SEQLEN]
            
            # 随机进行pitch shift数据增强
            shift = random.randint(-shift_range, shift_range)
            if shift != 0:
                # 对CQT特征进行pitch shift
                x_snip = pitch_shift_cqt(x_snip.T, shift).T
                # 对标签进行pitch shift
                t_snip = shift_lab(t_snip, shift)
            
            # 准备batch（单个样本）
            xbatch = x_snip[np.newaxis, :, :]  # 添加batch维度
            tbatch = t_snip[np.newaxis, :]     # 添加batch维度
            
            xbatch = torch.from_numpy(xbatch)
            tbatch = torch.from_numpy(tbatch)
            xbatch.requires_grad = True
            
            xbatch = xbatch.to(device)
            tbatch = tbatch.to(device)
            
            # Algorithm: update network with (X, y)[e]
            opt.zero_grad()
            pred, loss, weights_list, second = rnn(xbatch.float(), tbatch.long())
            loss.backward()
            opt.step()
            
            sum_loss += loss.data
            iter_count += 1
            epoch_iterations += 1
            
            # 如果达到最大迭代次数，停止
            if iter_count >= max_iterations:
                break
        
        print(f"Training loss: {sum_loss:.4f}")
        print(f"迭代次数: {iter_count}")
        temp = savefile + str(fold) + "-" + str(ep)
        torch.save(rnn, temp)
        print(f"保存模型: {temp}")
        print("----------------------------")
        
        if early_stopping:
            print("早停触发，结束训练")
            break


if __name__ == "__main__":
    # 示例：训练fold 1的模型
    TrainBTC_EvenChance(
        epoch=15,
        savefile="btc_even_chance",
        fold=1,
        shift_range=6,
        nclass=None,  # 使用默认的C.N_CHORDS
        early_stopping=False,
        max_iterations=None  # 自动计算
    )

