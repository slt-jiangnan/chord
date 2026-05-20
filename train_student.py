"""
训练学生模型，从多个专家模型中学习知识


- 使用多个专家模型（核心和弦专家、扩展和弦专家、复杂和弦专家）
- 基于专家模型预测与真实标签的交叉熵损失动态分配权重
- 损失函数：Loss_stu(x_i) = Loss_label(x_i) + ∂ * Loss_dis(x_i)
- Loss_dis(x_i) = Σ(μ_k / (μ_core + μ_extend + μ_complex)) * Loss_dis,k(x_i)
- μ_k = 1 / H(y_i, p(y|x_i; θ_k))

使用方法:
    python train_student.py
"""

import os.path
import random
import numpy as np
import torch
import torch.nn.functional as F
from utils.hparams import HParams
from utils import pytorch_utils
import const as C
import networks
import sys

# 添加base目录到路径
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'base'))

import voc

def PreprocessSpec(x):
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
    """
    newlab = np.array(lab)
    for i in range(len(lab)):
        if lab[i] == C.N_CHORDS - 1:
            newlab[i] = lab[i]
            continue
        
        temp = lab[i] % 12
        
        if shift < 0 and lab[i] < abs(shift):
            newlab[i] = 12 + lab[i] + shift
        elif lab[i] < 168:
            newlab[i] = (lab[i] + shift) % 12 + lab[i] - temp
        else:
            newlab[i] = C.N_CHORDS - 1
    
    return newlab

def pitch_shift_cqt(feat, shift):
    """
    对CQT特征进行pitch shift
    通过循环移位实现
    """
    if shift == 0:
        return feat
    
    bins_per_semitone = C.bins_per_octave // 12
    shift_bins = shift * bins_per_semitone
    shifted_feat = np.roll(feat, shift_bins, axis=0)
    
    return shifted_feat

def load_cqt_and_label(spec_path, lab_path):
    """
    加载已生成的CQT特征和标签
    """
    feat = np.load(spec_path)
    lab = LoadLabelArr(lab_path)
    minsz = min(feat.shape[0], lab.shape[0])
    feat = feat[:minsz, :]
    lab = lab[:minsz]
    return feat, lab

def compute_expert_weights(expert_logits_list, true_labels, temperature=1.0):
    """
    计算每个专家模型的权重
    基于专家模型预测与真实标签的交叉熵损失
    
    Args:
        expert_logits_list: 专家模型的logits列表 [(batch_size, seq_len, num_chords), ...]
        true_labels: 真实标签 (batch_size, seq_len)
        temperature: 温度参数，用于软化概率分布
    
    Returns:
        weights: 每个专家模型的权重列表 [weight1, weight2, ...]
    """
    weights = []
    
    for expert_logits in expert_logits_list:
        # 计算交叉熵损失
        expert_logits = expert_logits.float()
        expert_log_probs = F.log_softmax(expert_logits / temperature, dim=-1)
        
        # 展平
        labels_flat = true_labels.view(-1).long()
        log_probs_flat = expert_log_probs.view(-1, expert_log_probs.size(-1))
        
        # 计算交叉熵损失
        ce_loss = F.nll_loss(log_probs_flat, labels_flat, reduction='none')
        ce_loss_mean = ce_loss.mean()
        
        # μ_k = 1 / H(y_i, p(y|x_i; θ_k))
        # 避免除零，添加小的epsilon
        epsilon = 1e-8
        mu_k = 1.0 / (ce_loss_mean.item() + epsilon)
        
        weights.append(mu_k)
    
    return weights

def compute_distillation_loss(student_logits, expert_logits, temperature=1.0):
    """
    计算蒸馏损失（KL散度）
    
    Args:
        student_logits: 学生模型的logits (batch_size, seq_len, num_chords)
        expert_logits: 专家模型的logits (batch_size, seq_len, num_chords)
        temperature: 温度参数
    
    Returns:
        distillation_loss: 蒸馏损失
    """
    student_logits = student_logits.float()
    expert_logits = expert_logits.float()
    
    # 使用温度参数软化概率分布
    student_probs = F.softmax(student_logits / temperature, dim=-1)
    expert_log_probs = F.log_softmax(expert_logits / temperature, dim=-1)
    
    # 计算KL散度：KL(P_expert || P_student)
    # KL(P||Q) = Σ P * log(P/Q) = Σ P * log(P) - Σ P * log(Q)
    kl_div = F.kl_div(expert_log_probs, student_probs, reduction='none')
    
    # 对batch和sequence维度求平均
    distillation_loss = kl_div.sum(dim=-1).mean()
    
    return distillation_loss

def TrainStudent(epoch=10, savefile="", fold=1, alpha=0.5, temperature=1.0, shift_range=6,
                 core_expert_model_path="", extended_expert_model_path="", complex_expert_model_path=""):
    """
    训练学生模型，从多个专家模型中学习知识
    
    Args:
        epoch: 训练轮数
        savefile: 模型保存文件名前缀
        fold: 交叉验证的fold编号
        alpha: 蒸馏损失的权重系数 ∂
        temperature: 温度参数，用于软化概率分布
        shift_range: 音高偏移的范围
        core_expert_model_path: 核心和弦专家模型路径
        extended_expert_model_path: 扩展和弦专家模型路径
        complex_expert_model_path: 复杂和弦专家模型路径（可选）
    """
    all_folds = [1, 2, 3, 4, 5]
    exclude_fold = fold
    target_folds = [f for f in all_folds if f != exclude_fold]

    print(torch.cuda.is_available())
    print(f"训练学生模型，fold={fold}, alpha={alpha}, temperature={temperature}")

    # 加载专家模型
    device = torch.device("cuda:0")
    expert_models = []
    expert_names = []
    
    if core_expert_model_path and os.path.exists(core_expert_model_path):
        core_expert = torch.load(core_expert_model_path)
        core_expert.to(device)
        core_expert.eval()
        expert_models.append(core_expert)
        expert_names.append("core")
        print(f"加载核心和弦专家模型: {core_expert_model_path}")
    
    if extended_expert_model_path and os.path.exists(extended_expert_model_path):
        extended_expert = torch.load(extended_expert_model_path)
        extended_expert.to(device)
        extended_expert.eval()
        expert_models.append(extended_expert)
        expert_names.append("extended")
        print(f"加载扩展和弦专家模型: {extended_expert_model_path}")
    
    if complex_expert_model_path and os.path.exists(complex_expert_model_path):
        complex_expert = torch.load(complex_expert_model_path)
        complex_expert.to(device)
        complex_expert.eval()
        expert_models.append(complex_expert)
        expert_names.append("complex")
        print(f"加载复杂和弦专家模型: {complex_expert_model_path}")
    
    if len(expert_models) == 0:
        print("错误: 没有找到专家模型！")
        return

    print(f"共加载 {len(expert_models)} 个专家模型: {expert_names}")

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
        
        for spec_file in spec_filelist:
            spec_name = os.path.splitext(spec_file)[0]
            lab_file = None
            for lf in lab_filelist:
                if os.path.splitext(lf)[0] == spec_name:
                    lab_file = lf
                    break
            
            if lab_file is None:
                continue
            
            spec_file_path = os.path.join(spec_path, spec_file)
            lab_file_path = os.path.join(lab_path, lab_file)
            
            try:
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

    # 初始化学生模型
    config = HParams.load("run_config.yaml")
    student_model = networks.BTC_model(config=config.model).to(device)
    opt = torch.optim.Adam(student_model.parameters(), lr=0.0001)

    for ep in range(epoch):
        print(f"Epoch {ep+1}/{epoch}")
        student_model.train()
        sum_loss = 0.0
        sum_label_loss = 0.0
        sum_distill_loss = 0.0
        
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
                    x_snip = pitch_shift_cqt(x_snip.T, shift).T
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

            # 学生模型前向传播
            student_self_attn_output, _ = student_model.self_attn_layers(xbatch.float())
            student_logits = student_model.output_layer.output_projection(student_self_attn_output)
            
            # 计算标签损失 Loss_label(x_i)
            student_log_probs = F.log_softmax(student_logits, dim=-1)
            labels_flat = tbatch.view(-1).long()
            log_probs_flat = student_log_probs.view(-1, student_log_probs.size(-1))
            label_loss = F.nll_loss(log_probs_flat, labels_flat)

            # 获取专家模型的预测
            expert_logits_list = []
            with torch.no_grad():
                for expert_model in expert_models:
                    expert_self_attn_output, _ = expert_model.self_attn_layers(xbatch.float())
                    expert_logits = expert_model.output_layer.output_projection(expert_self_attn_output)
                    expert_logits_list.append(expert_logits)

            # 计算专家模型权重
            expert_weights = compute_expert_weights(expert_logits_list, tbatch, temperature)
            total_weight = sum(expert_weights)
            
            # 计算加权蒸馏损失 Loss_dis(x_i)
            distill_loss = 0.0
            for k, (expert_logits, mu_k) in enumerate(zip(expert_logits_list, expert_weights)):
                # 计算该专家模型的蒸馏损失
                dis_loss_k = compute_distillation_loss(student_logits, expert_logits, temperature)
                
                # 计算权重比例：μ_k / (μ_core + μ_extend + μ_complex)
                weight_ratio = mu_k / (total_weight + 1e-8)
                
                # 累加加权蒸馏损失
                distill_loss += weight_ratio * dis_loss_k

            # 总损失：Loss_stu(x_i) = Loss_label(x_i) + ∂ * Loss_dis(x_i)
            total_loss = label_loss + alpha * distill_loss

            total_loss.backward()
            opt.step()

            sum_loss += total_loss.data
            sum_label_loss += label_loss.data
            sum_distill_loss += distill_loss.data

        print(f"training loss: {sum_loss}")
        print(f"  label loss: {sum_label_loss}")
        print(f"  distill loss: {sum_distill_loss}")
        
        temp = savefile + str(fold) + "-" + str(ep)
        torch.save(student_model, temp)
        print(f"保存模型: {temp}")

        print("----------------------------")

if __name__ == "__main__":
    # 示例：训练fold 1的学生模型
    # 需要先训练好专家模型，然后提供模型路径
    
    TrainStudent(
        epoch=15,
        savefile="btc_student_with_core",
        fold=1,
        alpha=0.5,  # 蒸馏损失权重系数 ∂
        temperature=1.0,  # 温度参数
        shift_range=6,  # 音高偏移范围
        core_expert_model_path="btc_core_chords_expert1-3",  # 核心和弦专家模型路径
        extended_expert_model_path="btc_extended_chords_expert1-9",  # 扩展和弦专家模型路径
        complex_expert_model_path="btc_extended_chords_expert1-10"  # 复杂和弦专家模型路径（可选）
    )






