"""
绘制扩展和弦专家模型在不同epoch下的和弦质量精度变化趋势图
"""

import os
import sys
import glob
# 在导入matplotlib之前设置backend
import matplotlib
matplotlib.use('Agg')  # 使用非交互式backend，避免DLL问题
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import numpy as np
from collections import defaultdict

# 不使用中文字体，使用英文
# matplotlib.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
matplotlib.rcParams['axes.unicode_minus'] = False

# 导入必要的模块
import estimation
from evaluate_quality_accuracy import evaluate_quality_accuracy, get_quality_name

def get_epoch_from_model_name(model_name):
    """
    从模型文件名中提取epoch编号
    例如: btc_extended_chords_expert1-10 -> 10
    """
    try:
        parts = model_name.split('-')
        if len(parts) >= 2:
            epoch = int(parts[-1])
            return epoch
    except:
        pass
    return None

def find_model_files(model_prefix, max_epoch=None):
    """
    查找所有匹配的模型文件
    
    Args:
        model_prefix: 模型文件名前缀，例如 "btc_extended_chords_expert1-"
        max_epoch: 最大epoch数，如果为None则查找所有
    
    Returns:
        model_files: 排序后的模型文件列表 [(epoch, model_path), ...]
    """
    # 查找所有匹配的文件
    pattern = model_prefix + "*"
    all_files = glob.glob(pattern)
    
    model_files = []
    for file_path in all_files:
        # 跳过目录
        if os.path.isdir(file_path):
            continue
        
        epoch = get_epoch_from_model_name(os.path.basename(file_path))
        if epoch is not None:
            if max_epoch is None or epoch <= max_epoch:
                model_files.append((epoch, file_path))
    
    # 按epoch排序
    model_files.sort(key=lambda x: x[0])
    
    return model_files

def evaluate_model_epoch(model_path, fold=1):
    """
    对指定模型进行评估
    
    Args:
        model_path: 模型文件路径
        fold: 交叉验证的fold编号
    
    Returns:
        quality_accuracy: 字典，quality_id -> (correct_frames, total_frames, accuracy)
        acqa: 和弦质量平均精度
    """
    print(f"\n评估模型: {model_path}")
    
    # 进行预测
    print(f"  进行预测...")
    estimation.est(fold=fold, model_name=model_path)
    
    # 评估质量精度
    print(f"  评估质量精度...")
    quality_accuracy, acqa = evaluate_quality_accuracy(fold=fold)
    
    return quality_accuracy, acqa

def plot_quality_accuracy_trend(model_prefix="btc_extended_chords_expert1-", 
                                fold=1, 
                                max_epoch=None,
                                save_path=None):
    """
    绘制不同epoch下各和弦质量精度的变化趋势图
    
    Args:
        model_prefix: 模型文件名前缀
        fold: 交叉验证的fold编号
        max_epoch: 最大epoch数，如果为None则处理所有找到的模型
        save_path: 保存图片的路径，如果为None则不保存
    """
    print(f"查找模型文件: {model_prefix}*")
    
    # 查找所有模型文件
    model_files = find_model_files(model_prefix, max_epoch=max_epoch)
    
    if not model_files:
        print(f"错误: 未找到匹配的模型文件: {model_prefix}*")
        return
    
    print(f"找到 {len(model_files)} 个模型文件")
    for epoch, path in model_files:
        print(f"  Epoch {epoch}: {path}")
    
    # 收集所有epoch的数据
    epochs = []
    quality_accuracies_by_epoch = defaultdict(dict)  # epoch -> {quality_id: accuracy}
    acqas_by_epoch = {}  # epoch -> acqa
    
    for epoch, model_path in model_files:
        print(f"\n{'='*70}")
        print(f"处理 Epoch {epoch}")
        print(f"{'='*70}")
        
        try:
            quality_accuracy, acqa = evaluate_model_epoch(model_path, fold=fold)
            
            if quality_accuracy:
                epochs.append(epoch)
                acqas_by_epoch[epoch] = acqa
                
                # 记录每个质量的精度
                for quality_id, (_, _, accuracy) in quality_accuracy.items():
                    quality_accuracies_by_epoch[quality_id][epoch] = accuracy
        except Exception as e:
            print(f"处理 Epoch {epoch} 时出错: {e}")
            import traceback
            traceback.print_exc()
            continue
    
    if not epochs:
        print("错误: 没有成功评估任何模型")
        return
    
    epochs.sort()
    print(f"\n成功评估 {len(epochs)} 个epoch: {epochs}")
    
    # 准备绘图数据
    # 获取所有质量ID - 确保包含所有14种和弦质量（0-13）
    # 即使某些epoch没有该质量的数据，也要显示
    all_quality_ids = set(range(14))  # 0-13对应14种和弦质量
    # 也添加实际评估中出现的质量ID
    for quality_dict in quality_accuracies_by_epoch.values():
        all_quality_ids.update(quality_dict.keys())
    all_quality_ids = sorted(all_quality_ids)
    
    # 为每个质量准备数据
    quality_data = {}
    for quality_id in all_quality_ids:
        quality_data[quality_id] = {
            'name': get_quality_name(quality_id),
            'epochs': [],
            'accuracies': []
        }
        
        for epoch in epochs:
            if epoch in quality_accuracies_by_epoch[quality_id]:
                quality_data[quality_id]['epochs'].append(epoch)
                quality_data[quality_id]['accuracies'].append(
                    quality_accuracies_by_epoch[quality_id][epoch]
                )
    
    # 绘制图表
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 10))
    
    # 第一个子图：各和弦质量的精度趋势
    # 为每个质量分配颜色
    if len(all_quality_ids) > 0:
        # 使用tab20 colormap，支持最多20种颜色
        try:
            # 新版本matplotlib
            colormap = cm.tab20
        except AttributeError:
            # 旧版本matplotlib
            colormap = cm.get_cmap('tab20')
        colors = colormap(np.linspace(0, 1, len(all_quality_ids)))
        color_map = {qid: colors[i] for i, qid in enumerate(all_quality_ids)}
    else:
        color_map = {}
    
    # 确保所有14种质量都被绘制，即使某些epoch没有数据
    for quality_id in all_quality_ids:
        data = quality_data[quality_id]
        if data['epochs'] and len(data['epochs']) > 0:
            # 只有当有数据时才绘制
            ax1.plot(data['epochs'], data['accuracies'], 
                    marker='o', linewidth=2, markersize=6,
                    label=data['name'], color=color_map[quality_id],
                    alpha=0.8)
        else:
            # 即使没有数据，也在图例中显示（可选）
            # 这样可以看到所有14种质量
            pass
    
    ax1.set_xlabel('Epoch', fontsize=12, fontweight='bold')
    ax1.set_ylabel('Accuracy', fontsize=12, fontweight='bold')
    ax1.set_title(f'Extended Chords Expert Model - Quality Accuracy Trend (Fold {fold})', 
                 fontsize=14, fontweight='bold', pad=15)
    ax1.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=9, ncol=2)
    ax1.grid(True, alpha=0.3, linestyle='--')
    ax1.set_ylim([0, 1.0])
    # 设置x轴为整数刻度
    ax1.xaxis.set_major_locator(plt.MultipleLocator(1))
    ax1.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'{int(x)}'))
    
    # 第二个子图：ACQA趋势
    acqa_epochs = sorted(acqas_by_epoch.keys())
    acqa_values = [acqas_by_epoch[e] for e in acqa_epochs]
    
    ax2.plot(acqa_epochs, acqa_values, 
            marker='s', linewidth=2.5, markersize=8,
            color='red', label='ACQA', alpha=0.8)
    
    # 在点上添加数值标签
    for epoch, acqa in zip(acqa_epochs, acqa_values):
        ax2.text(epoch, acqa, f'{acqa:.3f}',
                ha='center', va='bottom', fontsize=9, fontweight='bold')
    
    ax2.set_xlabel('Epoch', fontsize=12, fontweight='bold')
    ax2.set_ylabel('ACQA (Average Chord Quality Accuracy)', fontsize=12, fontweight='bold')
    ax2.set_title(f'Extended Chords Expert Model - ACQA Trend (Fold {fold})', 
                 fontsize=14, fontweight='bold', pad=15)
    ax2.legend(loc='best', fontsize=11)
    ax2.grid(True, alpha=0.3, linestyle='--')
    ax2.set_ylim([0, max(1.0, max(acqa_values) * 1.1) if acqa_values else 1.0])
    # 设置x轴为整数刻度
    ax2.xaxis.set_major_locator(plt.MultipleLocator(1))
    ax2.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'{int(x)}'))
    
    plt.tight_layout()
    
    # 保存图片
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"\n图表已保存到: {save_path}")
    
    # 关闭图表以释放内存（使用Agg backend时不需要show）
    plt.close()
    
    # 打印汇总信息
    print(f"\n{'='*70}")
    print("评估汇总")
    print(f"{'='*70}")
    print(f"总epoch数: {len(epochs)}")
    print(f"Epoch范围: {min(epochs)} - {max(epochs)}")
    print(f"\n各质量在不同epoch的精度:")
    for quality_id in all_quality_ids:
        data = quality_data[quality_id]
        if data['epochs']:
            print(f"  {data['name']:15s}: ", end="")
            for epoch, acc in zip(data['epochs'], data['accuracies']):
                print(f"E{epoch}={acc:.3f} ", end="")
            print()
    
    print(f"\nACQA变化:")
    for epoch in acqa_epochs:
        print(f"  Epoch {epoch}: {acqas_by_epoch[epoch]:.4f}")

if __name__ == "__main__":
    import sys
    
    # 默认参数
    model_prefix = "btc_extended_chords_expert1-"
    fold = 1
    max_epoch = None
    
    # 从命令行参数获取
    if len(sys.argv) > 1:
        model_prefix = sys.argv[1]
    if len(sys.argv) > 2:
        fold = int(sys.argv[2])
    if len(sys.argv) > 3:
        max_epoch = int(sys.argv[3])
    
    print(f"模型前缀: {model_prefix}")
    print(f"Fold: {fold}")
    if max_epoch:
        print(f"最大Epoch: {max_epoch}")
    
    # 创建输出目录
    output_dir = os.path.join("Datas/test", f"fold_{fold}")
    os.makedirs(output_dir, exist_ok=True)
    
    # 保存路径
    save_path = os.path.join(output_dir, "quality_accuracy_trend.png")
    
    # 绘制趋势图
    plot_quality_accuracy_trend(
        model_prefix=model_prefix,
        fold=fold,
        max_epoch=max_epoch,
        save_path=save_path
    )

