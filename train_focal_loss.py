"""
使用 Focal Loss 训练模型
Focal Loss 用于解决类别不平衡问题，降低易分类样本的损失权重

Focal Loss 公式: FL = (1-pt)^γ * log(pt)
其中:
- pt 是真实类别的预测概率
- γ 是 focusing parameter，控制易分类样本的权重降低程度
"""

import os
import random
import numpy as np
import torch
import torch.nn.functional as F
from collections import defaultdict
from utils.hparams import HParams
import const as C
import networks
from training import (
    load_cqt_and_label, 
    pitch_shift_cqt, 
    shift_lab
)


def focal_loss(pred, labels, gamma=2.0, alpha=None):
    """
    计算 Focal Loss
    
    FL = (1-pt)^γ * log(pt)
    其中 pt 是真实类别的预测概率
    
    Args:
        pred: 模型预测输出logits (batch_size, seq_len, num_chords)
        labels: 真实标签 (batch_size, seq_len)
        gamma: focusing parameter，控制易分类样本的权重降低程度（默认2.0）
        alpha: 平衡因子，如果为None则不使用（可选）
    
    Returns:
        focal_loss: Focal Loss值
    """
    # 确保pred是Float类型的logits
    if pred.dtype == torch.long:
        raise ValueError("pred应该是logits（Float类型），而不是预测ID（Long类型）")
    
    # 计算logits和log概率
    logits = pred.float()  # (batch_size, seq_len, num_chords)
    log_probs = F.log_softmax(logits, dim=-1)
    probs = F.softmax(logits, dim=-1)
    
    # 将labels和log_probs展平
    labels_flat = labels.view(-1).long()  # (batch_size * seq_len,)
    log_probs_flat = log_probs.view(-1, log_probs.size(-1))  # (batch_size * seq_len, num_chords)
    probs_flat = probs.view(-1, probs.size(-1))  # (batch_size * seq_len, num_chords)
    
    # 获取真实类别的log概率和概率
    # 使用gather来获取每个样本对应真实类别的概率
    labels_expanded = labels_flat.unsqueeze(1)  # (batch_size * seq_len, 1)
    pt = probs_flat.gather(1, labels_expanded).squeeze(1)  # (batch_size * seq_len,)
    log_pt = log_probs_flat.gather(1, labels_expanded).squeeze(1)  # (batch_size * seq_len,)
    
    # 计算 Focal Loss: FL = (1-pt)^γ * log(pt)
    # 注意：log_pt 已经是负数（因为log概率），所以这里直接使用
    # 如果使用标准的交叉熵损失，应该是 -log_pt
    # 但根据用户给出的公式 FL = (1-pt)^γ * log(pt)，这里使用 log_pt（已经是log）
    focal_weight = (1 - pt) ** gamma
    focal_loss_per_sample = focal_weight * log_pt
    
    # 如果使用alpha平衡因子
    if alpha is not None:
        if isinstance(alpha, (list, tuple, np.ndarray)):
            # alpha是每个类别的权重
            alpha_tensor = torch.tensor(alpha, device=labels_flat.device, dtype=torch.float32)
            alpha_selected = alpha_tensor[labels_flat]
            focal_loss_per_sample = alpha_selected * focal_loss_per_sample
        else:
            # alpha是标量
            focal_loss_per_sample = alpha * focal_loss_per_sample
    
    # 计算平均损失（注意：log_pt是负数，所以focal_loss_per_sample也是负数）
    # 我们需要取负号使其为正数，然后取平均
    focal_loss_value = -focal_loss_per_sample.mean()
    
    return focal_loss_value


def TrainBTC_FocalLoss(epoch=50, 
                       savefile="btc_focal_loss",
                       fold=1,
                       shift_range=6,
                       gamma=2.0,
                       alpha=None):
    """
    使用 Focal Loss 训练模型
    
    Focal Loss 用于解决类别不平衡问题：
    - 降低易分类样本的损失权重
    - 提高难分类样本和稀有类别的相对重要性
    
    Args:
        epoch: 训练轮数
        savefile: 模型保存文件名前缀
        fold: 交叉验证的fold编号
        shift_range: 音高偏移的范围（默认6，即可以偏移-6到+6个半音）
        gamma: focusing parameter，控制易分类样本的权重降低程度（默认2.0）
        alpha: 平衡因子，可以是标量或每个类别的权重列表（可选）
    """
    all_folds = [1, 2, 3, 4, 5]
    exclude_fold = fold
    target_folds = [f for f in all_folds if f != exclude_fold]
    
    print(torch.cuda.is_available())
    print(f"训练模型（Focal Loss），fold={fold}, shift_range={shift_range}")
    print(f"Focal Loss 参数: gamma={gamma}, alpha={alpha}")
    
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
    
    # 初始化模型
    device = torch.device("cuda:0")
    config = HParams.load("run_config.yaml")
    rnn = networks.BTC_model(config=config.model).to(device)
    opt = torch.optim.Adam(rnn.parameters(), lr=0.0001)
    
    # 计算训练样本数
    total_frames = np.sum(sizes)
    num_samples = total_frames // C.DECODER_TRAIN_SEQLEN * 24
    print(f"训练样本数: {num_samples}")
    
    # 训练循环
    for ep in range(epoch):
        print(f"\n{'='*70}")
        print(f"Epoch {ep+1}/{epoch}")
        print(f"{'='*70}")
        rnn.train()
        sum_loss = 0.0
        
        # 生成训练批次
        for batch_idx in range(0, num_samples, C.DECODER_TRAIN_BATCH):
            xbatch = []
            tbatch = []
            
            batch_size = min(C.DECODER_TRAIN_BATCH, num_samples - batch_idx)
            
            for _ in range(batch_size):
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
                
                # 随机进行pitch shift数据增强
                shift = random.randint(-shift_range, shift_range)
                if shift != 0:
                    # 对CQT特征进行pitch shift
                    x_snip = pitch_shift_cqt(x_snip.T, shift).T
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
            
            # 计算 Focal Loss
            loss = focal_loss(logits, tbatch, gamma=gamma, alpha=alpha)
            
            loss.backward()
            opt.step()
            
            sum_loss += loss.data
        
        print(f"Training loss: {sum_loss:.4f}")
        temp = savefile + str(fold) + "-" + str(ep)
        torch.save(rnn, temp)
        print(f"保存模型: {temp}")
        print("----------------------------")


if __name__ == "__main__":
    # 示例：训练fold 1的模型
    TrainBTC_FocalLoss(
        epoch=15,
        savefile="btc_focal_loss",
        fold=1,
        shift_range=6,
        gamma=5.0,  # focusing parameter，控制易分类样本的权重降低程度
        alpha=None  # 平衡因子，如果为None则不使用
    )




