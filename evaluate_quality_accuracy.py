"""
计算测试集上每个和弦质量的精度

对于每个和弦质量（如maj, min等），计算：
精度 = 预测正确的该质量和弦帧数 / 全部该质量和弦帧数
"""

import numpy as np
import os
import sys
from collections import defaultdict

# 添加base目录到路径
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'base'))

import const as C
import voc

def LoadLabelArr(labfile, hop_size=C.hop_size):
    """
    加载标签文件，使用voc中的映射规则将和弦标签转换为ID
    返回映射后的ID数组
    """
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

def get_quality_id(chord_id):
    """
    从和弦ID中提取质量ID（quality_id）
    """
    if chord_id == C.N_CHORDS - 1:
        return -1  # N和弦的特殊标记
    return chord_id // 12

def get_quality_name(quality_id):
    """
    根据质量ID获取质量名称
    """
    if quality_id == -1:
        return "N"
    
    quality_map = {
        0: 'maj', 1: 'min', 2: 'aug', 3: 'dim', 4: 'sus4', 5: 'sus2',
        6: '7', 7: 'maj7', 8: 'min7', 9: 'minmaj7', 10: 'maj6', 11: 'min6',
        12: 'dim7', 13: 'hdim7'
    }
    return quality_map.get(quality_id, f'unknown_{quality_id}')

def evaluate_quality_accuracy(fold=1, est_lab_dir=None, real_lab_dir=None):
    """
    计算测试集上每个和弦质量的精度
    
    Args:
        fold: 交叉验证的fold编号
        est_lab_dir: 预测标签目录，如果为None则使用默认路径
        real_lab_dir: 真实标签目录，如果为None则使用默认路径
    
    Returns:
        quality_accuracy: 字典，quality_id -> (correct_frames, total_frames, accuracy)
        acqa: 和弦质量平均精度（Average Chord Quality Accuracy）
    """
    # 设置默认路径
    if est_lab_dir is None:
        est_lab_dir = os.path.join("Datas/test", f"fold_{fold}", "lab")
    if real_lab_dir is None:
        real_lab_dir = os.path.join("Datas/test", f"fold_{fold}", "real_lab")
    
    if not os.path.exists(est_lab_dir):
        print(f"错误: 预测标签目录不存在: {est_lab_dir}")
        return {}
    
    if not os.path.exists(real_lab_dir):
        print(f"错误: 真实标签目录不存在: {real_lab_dir}")
        return {}
    
    # 获取所有.lab文件
    est_files = [f for f in os.listdir(est_lab_dir) if f.endswith('.lab')]
    real_files = [f for f in os.listdir(real_lab_dir) if f.endswith('.lab')]
    
    # 确保文件列表匹配
    est_files.sort()
    real_files.sort()
    
    if len(est_files) != len(real_files):
        print(f"警告: 预测文件数({len(est_files)})和真实文件数({len(real_files)})不匹配")
    
    # 统计每个quality的正确帧数和总帧数
    quality_correct = defaultdict(int)  # quality_id -> 正确帧数
    quality_total = defaultdict(int)   # quality_id -> 总帧数
    
    print(f"处理 {len(est_files)} 个文件...")
    
    for est_file, real_file in zip(est_files, real_files):
        if est_file != real_file:
            print(f"警告: 文件名不匹配: {est_file} vs {real_file}")
            continue
        
        est_path = os.path.join(est_lab_dir, est_file)
        real_path = os.path.join(real_lab_dir, real_file)
        
        try:
            # 加载预测和真实标签
            est_labels = LoadLabelArr(est_path)
            real_labels = LoadLabelArr(real_path)
            
            # 确保长度一致
            minsz = min(len(est_labels), len(real_labels))
            est_labels = est_labels[:minsz]
            real_labels = real_labels[:minsz]
            
            # 统计每个quality的精度
            for est_id, real_id in zip(est_labels, real_labels):
                real_quality_id = get_quality_id(real_id)
                
                # 跳过N和弦
                if real_quality_id == -1:
                    continue
                
                # 统计该quality的总帧数
                quality_total[real_quality_id] += 1
                
                # 检查预测是否正确（比较quality_id）
                est_quality_id = est_id
                if est_quality_id == real_id:
                    quality_correct[real_quality_id] += 1
        
        except Exception as e:
            print(f"处理文件 {est_file} 时出错: {e}")
            continue
    
    # 计算精度
    quality_accuracy = {}
    for quality_id in quality_total.keys():
        correct = quality_correct.get(quality_id, 0)
        total = quality_total[quality_id]
        accuracy = correct / total if total > 0 else 0.0
        quality_accuracy[quality_id] = (correct, total, accuracy)
    
    # 计算ACQA（和弦质量平均精度）：所有和弦质量的精度之和除以和弦质量的数量
    if quality_accuracy:
        acqa = sum(accuracy for _, (_, _, accuracy) in quality_accuracy.items()) / len(quality_accuracy)
    else:
        acqa = 0.0
    
    return quality_accuracy, acqa

def print_quality_accuracy(quality_accuracy, acqa=None):
    """
    打印和弦质量精度结果
    
    Args:
        quality_accuracy: 字典，quality_id -> (correct_frames, total_frames, accuracy)
        acqa: 和弦质量平均精度（Average Chord Quality Accuracy），如果为None则自动计算
    """
    print("\n" + "=" * 70)
    print("和弦质量精度统计结果")
    print("=" * 70)
    print(f"{'质量ID':<10} {'和弦质量':<20} {'正确帧数':<15} {'总帧数':<15} {'精度':<10}")
    print("-" * 70)
    
    # 按质量ID排序
    sorted_qualities = sorted(quality_accuracy.items())
    
    for quality_id, (correct, total, accuracy) in sorted_qualities:
        quality_name = get_quality_name(quality_id)
        print(f"{quality_id:<10} {quality_name:<20} {correct:<15} {total:<15} {accuracy:.4f}")
    
    print("=" * 70)
    
    # 计算总体统计
    total_correct = sum(correct for _, (correct, _, _) in quality_accuracy.items())
    total_frames = sum(total for _, (_, total, _) in quality_accuracy.items())
    overall_accuracy = total_correct / total_frames if total_frames > 0 else 0.0
    
    # 计算ACQA（如果未提供）
    if acqa is None:
        if quality_accuracy:
            acqa = sum(accuracy for _, (_, _, accuracy) in quality_accuracy.items()) / len(quality_accuracy)
        else:
            acqa = 0.0
    
    print(f"\n总体统计:")
    print(f"  总正确帧数: {total_correct}")
    print(f"  总帧数: {total_frames}")
    print(f"  总体精度: {overall_accuracy:.4f}")
    print(f"  ACQA (和弦质量平均精度): {acqa:.4f}")
    print("=" * 70)

def save_quality_accuracy(quality_accuracy, output_file, acqa=None):
    """
    保存和弦质量精度结果到文件
    
    Args:
        quality_accuracy: 字典，quality_id -> (correct_frames, total_frames, accuracy)
        output_file: 输出文件路径
        acqa: 和弦质量平均精度（Average Chord Quality Accuracy），如果为None则自动计算
    """
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write("和弦质量精度统计结果\n")
        f.write("=" * 70 + "\n")
        f.write(f"{'质量ID':<10} {'和弦质量':<20} {'正确帧数':<15} {'总帧数':<15} {'精度':<10}\n")
        f.write("-" * 70 + "\n")
        
        sorted_qualities = sorted(quality_accuracy.items())
        
        for quality_id, (correct, total, accuracy) in sorted_qualities:
            quality_name = get_quality_name(quality_id)
            f.write(f"{quality_id:<10} {quality_name:<20} {correct:<15} {total:<15} {accuracy:.4f}\n")
        
        f.write("=" * 70 + "\n")
        
        total_correct = sum(correct for _, (correct, _, _) in quality_accuracy.items())
        total_frames = sum(total for _, (_, total, _) in quality_accuracy.items())
        overall_accuracy = total_correct / total_frames if total_frames > 0 else 0.0
        
        # 计算ACQA（如果未提供）
        if acqa is None:
            if quality_accuracy:
                acqa = sum(accuracy for _, (_, _, accuracy) in quality_accuracy.items()) / len(quality_accuracy)
            else:
                acqa = 0.0
        
        f.write(f"\n总体统计:\n")
        f.write(f"  总正确帧数: {total_correct}\n")
        f.write(f"  总帧数: {total_frames}\n")
        f.write(f"  总体精度: {overall_accuracy:.4f}\n")
        f.write(f"  ACQA (和弦质量平均精度): {acqa:.4f}\n")
        f.write("=" * 70 + "\n")

if __name__ == "__main__":
    import sys
    
    # 默认fold为1
    fold = 1
    if len(sys.argv) > 1:
        fold = int(sys.argv[1])
    
    print(f"评估 fold {fold} 的和弦质量精度...")
    
    # 计算精度
    quality_accuracy, acqa = evaluate_quality_accuracy(fold=fold)
    if quality_accuracy:
        # 打印结果
        print_quality_accuracy(quality_accuracy, acqa)
        
        # 保存结果
        output_file = os.path.join("Datas/test", f"fold_{fold}", "quality_accuracy.txt")
        save_quality_accuracy(quality_accuracy, output_file, acqa)
        print(f"\n结果已保存到: {output_file}")
    else:
        print("未找到有效的结果")




