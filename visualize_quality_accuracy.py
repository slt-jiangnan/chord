"""
可视化和弦质量精度结果
包括柱状图、ACQA值等
"""

import os
import sys
# 在导入matplotlib之前设置backend
import matplotlib
matplotlib.use('Agg')  # 使用非交互式backend，避免DLL问题
import matplotlib.pyplot as plt
import numpy as np

# 设置中文字体
matplotlib.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
matplotlib.rcParams['axes.unicode_minus'] = False

# 添加base目录到路径
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'base'))

from evaluate_quality_accuracy import evaluate_quality_accuracy, get_quality_name, print_quality_accuracy

def plot_quality_accuracy(quality_accuracy, acqa=None, fold=1, save_path=None):
    """
    绘制和弦质量精度柱状图
    
    Args:
        quality_accuracy: 字典，quality_id -> (correct_frames, total_frames, accuracy)
        acqa: 和弦质量平均精度（Average Chord Quality Accuracy）
        fold: 交叉验证的fold编号
        save_path: 保存图片的路径，如果为None则不保存
    """
    # 按质量ID排序
    sorted_qualities = sorted(quality_accuracy.items())
    
    # 提取数据
    quality_ids = [qid for qid, _ in sorted_qualities]
    quality_names = [get_quality_name(qid) for qid in quality_ids]
    accuracies = [acc for _, (_, _, acc) in sorted_qualities]
    
    # 创建图表
    fig, ax = plt.subplots(figsize=(14, 8))
    
    # 绘制柱状图
    bars = ax.bar(range(len(quality_names)), accuracies, 
                  color='steelblue', alpha=0.7, edgecolor='black', linewidth=1.2)
    
    # 在柱状图上添加数值标签
    for i, (bar, acc) in enumerate(zip(bars, accuracies)):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{acc:.3f}',
                ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    # 如果有ACQA值，添加水平参考线
    if acqa is not None:
        ax.axhline(y=acqa, color='red', linestyle='--', linewidth=2, 
                  label=f'ACQA = {acqa:.4f}')
        ax.legend(loc='upper right', fontsize=12)
    
    # 设置x轴标签
    ax.set_xticks(range(len(quality_names)))
    ax.set_xticklabels(quality_names, rotation=45, ha='right', fontsize=11)
    
    # 设置y轴
    ax.set_ylabel('精度 (Accuracy)', fontsize=13, fontweight='bold')
    ax.set_ylim([0, max(1.0, max(accuracies) * 1.1)])
    ax.grid(axis='y', alpha=0.3, linestyle='--')
    
    # 设置标题
    title = f'和弦质量精度统计 - Fold {fold}'
    if acqa is not None:
        title += f'\nACQA = {acqa:.4f}'
    ax.set_title(title, fontsize=15, fontweight='bold', pad=20)
    
    # 调整布局
    plt.tight_layout()
    
    # 保存图片
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"图表已保存到: {save_path}")
    
    # 关闭图表以释放内存（使用Agg backend时不需要show）
    plt.close()

def plot_quality_accuracy_comparison(folds=[1, 2, 3, 4, 5], save_path=None):
    """
    比较多个fold的和弦质量精度
    
    Args:
        folds: fold编号列表
        save_path: 保存图片的路径，如果为None则不保存
    """
    all_quality_accuracies = {}
    all_acqas = {}
    
    # 收集所有fold的数据
    for fold in folds:
        quality_accuracy, acqa = evaluate_quality_accuracy(fold=fold)
        if quality_accuracy:
            all_quality_accuracies[fold] = quality_accuracy
            all_acqas[fold] = acqa
    
    if not all_quality_accuracies:
        print("未找到有效的数据")
        return
    
    # 获取所有质量ID（取第一个fold的质量ID作为参考）
    first_fold = list(all_quality_accuracies.keys())[0]
    quality_ids = sorted(all_quality_accuracies[first_fold].keys())
    quality_names = [get_quality_name(qid) for qid in quality_ids]
    
    # 准备数据
    x = np.arange(len(quality_names))
    width = 0.8 / len(folds)  # 柱状图宽度
    
    # 创建图表
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(16, 12))
    
    # 第一个子图：每个质量的精度对比
    colors = plt.cm.Set3(np.linspace(0, 1, len(folds)))
    for i, fold in enumerate(folds):
        if fold not in all_quality_accuracies:
            continue
        accuracies = [all_quality_accuracies[fold].get(qid, (0, 0, 0.0))[2] for qid in quality_ids]
        offset = (i - len(folds)/2 + 0.5) * width
        ax1.bar(x + offset, accuracies, width, label=f'Fold {fold}', 
               color=colors[i], alpha=0.8, edgecolor='black', linewidth=0.5)
    
    ax1.set_xlabel('和弦质量', fontsize=12, fontweight='bold')
    ax1.set_ylabel('精度 (Accuracy)', fontsize=12, fontweight='bold')
    ax1.set_title('不同Fold的和弦质量精度对比', fontsize=14, fontweight='bold', pad=15)
    ax1.set_xticks(x)
    ax1.set_xticklabels(quality_names, rotation=45, ha='right', fontsize=10)
    ax1.legend(loc='upper right', fontsize=10)
    ax1.grid(axis='y', alpha=0.3, linestyle='--')
    ax1.set_ylim([0, 1.0])
    
    # 第二个子图：ACQA对比
    fold_labels = [f'Fold {f}' for f in folds if f in all_acqas]
    acqa_values = [all_acqas[f] for f in folds if f in all_acqas]
    
    bars = ax2.bar(fold_labels, acqa_values, color='coral', alpha=0.7, 
                   edgecolor='black', linewidth=1.5)
    
    # 添加数值标签
    for bar, acqa in zip(bars, acqa_values):
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., height,
                f'{acqa:.4f}',
                ha='center', va='bottom', fontsize=11, fontweight='bold')
    
    # 计算平均ACQA
    if acqa_values:
        avg_acqa = np.mean(acqa_values)
        ax2.axhline(y=avg_acqa, color='red', linestyle='--', linewidth=2,
                   label=f'平均 ACQA = {avg_acqa:.4f}')
        ax2.legend(loc='upper right', fontsize=11)
    
    ax2.set_ylabel('ACQA (和弦质量平均精度)', fontsize=12, fontweight='bold')
    ax2.set_title('不同Fold的ACQA对比', fontsize=14, fontweight='bold', pad=15)
    ax2.grid(axis='y', alpha=0.3, linestyle='--')
    ax2.set_ylim([0, max(1.0, max(acqa_values) * 1.1) if acqa_values else 1.0])
    
    plt.tight_layout()
    
    # 保存图片
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"对比图表已保存到: {save_path}")
    
    # 显示图表
    plt.show()

def plot_quality_accuracy_with_details(quality_accuracy, acqa=None, fold=1, save_path=None):
    """
    绘制详细的和弦质量精度图表，包括正确帧数和总帧数
    
    Args:
        quality_accuracy: 字典，quality_id -> (correct_frames, total_frames, accuracy)
        acqa: 和弦质量平均精度（Average Chord Quality Accuracy）
        fold: 交叉验证的fold编号
        save_path: 保存图片的路径，如果为None则不保存
    """
    # 按质量ID排序
    sorted_qualities = sorted(quality_accuracy.items())
    
    # 提取数据
    quality_ids = [qid for qid, _ in sorted_qualities]
    quality_names = [get_quality_name(qid) for qid in quality_ids]
    corrects = [correct for _, (correct, _, _) in sorted_qualities]
    totals = [total for _, (_, total, _) in sorted_qualities]
    accuracies = [acc for _, (_, _, acc) in sorted_qualities]
    
    # 创建图表
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 10))
    
    # 第一个子图：精度柱状图
    bars1 = ax1.bar(range(len(quality_names)), accuracies, 
                   color='steelblue', alpha=0.7, edgecolor='black', linewidth=1.2)
    
    # 添加数值标签
    for i, (bar, acc) in enumerate(zip(bars1, accuracies)):
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height,
                f'{acc:.3f}',
                ha='center', va='bottom', fontsize=9, fontweight='bold')
    
    # 如果有ACQA值，添加水平参考线
    if acqa is not None:
        ax1.axhline(y=acqa, color='red', linestyle='--', linewidth=2, 
                  label=f'ACQA = {acqa:.4f}')
        ax1.legend(loc='upper right', fontsize=11)
    
    ax1.set_xticks(range(len(quality_names)))
    ax1.set_xticklabels(quality_names, rotation=45, ha='right', fontsize=10)
    ax1.set_ylabel('精度 (Accuracy)', fontsize=12, fontweight='bold')
    ax1.set_ylim([0, max(1.0, max(accuracies) * 1.1)])
    ax1.grid(axis='y', alpha=0.3, linestyle='--')
    ax1.set_title(f'和弦质量精度统计 - Fold {fold}', fontsize=13, fontweight='bold', pad=15)
    
    # 第二个子图：正确帧数和总帧数对比
    x = np.arange(len(quality_names))
    width = 0.35
    
    bars2 = ax2.bar(x - width/2, corrects, width, label='正确帧数', 
                   color='green', alpha=0.7, edgecolor='black', linewidth=1)
    bars3 = ax2.bar(x + width/2, totals, width, label='总帧数', 
                   color='orange', alpha=0.7, edgecolor='black', linewidth=1)
    
    # 添加数值标签
    for bars in [bars2, bars3]:
        for bar in bars:
            height = bar.get_height()
            if height > 0:
                ax2.text(bar.get_x() + bar.get_width()/2., height,
                        f'{int(height)}',
                        ha='center', va='bottom', fontsize=8)
    
    ax2.set_xticks(x)
    ax2.set_xticklabels(quality_names, rotation=45, ha='right', fontsize=10)
    ax2.set_ylabel('帧数', fontsize=12, fontweight='bold')
    ax2.set_title('正确帧数与总帧数对比', fontsize=13, fontweight='bold', pad=15)
    ax2.legend(loc='upper right', fontsize=11)
    ax2.grid(axis='y', alpha=0.3, linestyle='--')
    
    plt.tight_layout()
    
    # 保存图片
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"详细图表已保存到: {save_path}")
    
    # 显示图表
    plt.show()

if __name__ == "__main__":
    import sys
    
    # 默认fold为1
    fold = 1
    if len(sys.argv) > 1:
        fold = int(sys.argv[1])
    
    print(f"可视化 fold {fold} 的和弦质量精度...")
    
    # 计算精度
    quality_accuracy, acqa = evaluate_quality_accuracy(fold=fold)
    
    if quality_accuracy:
        # 打印结果
        print_quality_accuracy(quality_accuracy, acqa)
        
        # 创建输出目录
        output_dir = os.path.join("Datas/test", f"fold_{fold}")
        os.makedirs(output_dir, exist_ok=True)
        
        # 绘制简单柱状图
        save_path1 = os.path.join(output_dir, "quality_accuracy_chart.png")
        plot_quality_accuracy(quality_accuracy, acqa, fold=fold, save_path=save_path1)
        
        # 绘制详细图表
        save_path2 = os.path.join(output_dir, "quality_accuracy_detailed.png")
        plot_quality_accuracy_with_details(quality_accuracy, acqa, fold=fold, save_path=save_path2)
        
        print(f"\n图表已保存到:")
        print(f"  - {save_path1}")
        print(f"  - {save_path2}")
    else:
        print("未找到有效的结果")
    
    # 如果需要对比多个fold，取消下面的注释
    # print("\n对比所有fold的和弦质量精度...")
    # comparison_path = os.path.join("Datas/test", "quality_accuracy_comparison.png")
    # plot_quality_accuracy_comparison(folds=[1, 2, 3, 4, 5], save_path=comparison_path)

