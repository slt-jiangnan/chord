"""
评估三个模型在不同和弦质量上的精度对比
分别加载三个模型，进行预测，然后绘制柱状图对比
"""

import os
import sys
import matplotlib
matplotlib.use('Agg')  # 使用非交互式backend，避免DLL问题
import matplotlib.pyplot as plt
import numpy as np

# 导入必要的模块
import estimation
from evaluate_quality_accuracy import evaluate_quality_accuracy, get_quality_name

# 设置中文字体（如果需要）
# matplotlib.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
matplotlib.rcParams['axes.unicode_minus'] = False


def evaluate_model(model_name, model_label, fold=1, est_lab_dir=None):
    """
    评估单个模型的和弦质量精度
    
    Args:
        model_name: 模型文件路径
        model_label: 模型标签（用于显示）
        fold: 交叉验证的fold编号
        est_lab_dir: 预测标签保存目录，如果为None则使用默认路径
    
    Returns:
        quality_accuracy: 字典，quality_id -> (correct_frames, total_frames, accuracy)
        acqa: 和弦质量平均精度
    """
    print(f"\n{'='*70}")
    print(f"评估模型: {model_label}")
    print(f"模型路径: {model_name}")
    print(f"{'='*70}")
    
    # 设置预测标签保存目录（为每个模型创建单独的子目录）
    if est_lab_dir is None:
        # 使用模型标签创建子目录名（去除空格和特殊字符）
        safe_label = model_label.replace(" ", "_").replace("-", "_")
        est_lab_dir = os.path.join("Datas/test", f"fold_{fold}", f"lab_{safe_label}")
    
    # 确保目录存在
    os.makedirs(est_lab_dir, exist_ok=True)
    
    # 临时修改estimation.est()的输出路径
    # 由于estimation.est()内部硬编码了路径，我们需要修改它或者创建一个包装函数
    # 这里我们直接调用estimation.est()，但需要手动处理输出路径
    
    # 进行预测（使用自定义的est函数）
    print(f"进行预测...")
    print(f"预测结果保存到: {est_lab_dir}")
    _est_with_custom_dir(fold=fold, model_name=model_name, output_dir=est_lab_dir)
    
    # 评估质量精度
    print(f"评估质量精度...")
    quality_accuracy, acqa = evaluate_quality_accuracy(fold=fold, est_lab_dir=est_lab_dir)
    
    print(f"ACQA: {acqa:.4f}")
    
    return quality_accuracy, acqa


def _est_with_custom_dir(fold=1, model_name='', output_dir=None):
    """
    使用自定义输出目录进行预测（基于estimation.est()修改）
    
    Args:
        fold: 交叉验证的fold编号
        model_name: 模型文件路径
        output_dir: 输出目录
    """
    import const as C
    import numpy as np
    import torch
    from librosa.util import find_files
    
    base_path = "Datas/test"
    folder_name = f"fold_{fold}"
    folder_path = os.path.join(base_path, folder_name)
    folder_path += '/spec'
    list_feat = np.array(find_files(folder_path, ext="npy"))
    
    device = torch.device("cuda:0")
    model = torch.load(model_name)
    model.to(device)
    
    for f_feat in list_feat:
        f_feat_name = os.path.splitext(f_feat)[0]
        f_feat_name = os.path.basename(f_feat_name)
        
        # 使用自定义输出目录
        if output_dir is None:
            path_estfile = os.path.join("Datas/test/" + f"fold_{fold}/lab/" + f_feat_name + ".lab")
        else:
            path_estfile = os.path.join(output_dir, f_feat_name + ".lab")
        
        os.makedirs(os.path.dirname(path_estfile), exist_ok=True)
        labfile = open(path_estfile, "w")
        print("Estimating: %s" % path_estfile)
        
        feat = np.load(f_feat)
        feature = np.abs(feat).T.astype(np.float32)
        feat = np.log(np.maximum(feature, 0.00001))
        feat = (feat - np.mean(feat)) / np.var(feat)
        n_timestep = 108
        num_pad = n_timestep - (feat.shape[0] % n_timestep)
        feat = np.pad(feat, ((0, num_pad), (0, 0)), mode="constant", constant_values=0)
        
        num_instance = feat.shape[0] // n_timestep
        
        start_time = 0.0
        lines = []
        
        notes = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']
        triad_qualities = ["maj", "min", "aug", "dim", "sus4", "sus2", "7", "maj7", "min7", "minmaj7", "maj6", "min6", "dim7", "hdim7"]
        
        def id2signature(id_triad):
            if id_triad == C.N_CHORDS - 1:
                return "N"
            note_root = notes[id_triad % 12]
            quality = triad_qualities[id_triad // 12]
            sig = note_root + ":" + quality
            return sig
        
        with torch.no_grad():
            model.eval()
            feat = torch.tensor(feat, dtype=torch.float32).unsqueeze(0).to(device)
            for t in range(num_instance):
                self_attn_output, _ = model.self_attn_layers(feat[:, n_timestep * t:n_timestep * (t + 1), :])
                prediction, _ = model.output_layer(self_attn_output)
                prediction = prediction.squeeze()
                
                for i in range(n_timestep):
                    if t == 0 and i == 0:
                        prev_chord = prediction[i].item()
                        continue
                    if prediction[i].item() != prev_chord:
                        lines.append(
                            '%.3f %.3f %s\n' % (start_time, C.hop_size / float(C.SR) * (n_timestep * t + i), id2signature(prev_chord)))
                        start_time = C.hop_size / float(C.SR) * (n_timestep * t + i)
                        prev_chord = prediction[i].item()
                    if t == num_instance - 1 and i + num_pad == n_timestep:
                        if start_time != C.hop_size / float(C.SR) * (n_timestep * t + i):
                            lines.append('%.3f %.3f %s\n' % (
                                start_time, C.hop_size / float(C.SR) * (n_timestep * t + i), id2signature(prev_chord)))
                        break
            for line in lines:
                labfile.write(line)
        
        labfile.close()


def plot_models_comparison(model_results, save_path=None):
    """
    绘制三个模型在不同和弦质量上的精度对比柱状图
    
    Args:
        model_results: 列表，每个元素为 (model_label, quality_accuracy, acqa)
        save_path: 保存图片的路径，如果为None则不保存
    """
    if len(model_results) == 0:
        print("错误: 没有模型结果")
        return
    
    # 获取所有质量ID
    all_quality_ids = set()
    for _, quality_accuracy, _ in model_results:
        all_quality_ids.update(quality_accuracy.keys())
    all_quality_ids = sorted(all_quality_ids)
    
    # 准备数据
    quality_names = [get_quality_name(qid) for qid in all_quality_ids]
    model_labels = [label for label, _, _ in model_results]
    
    # 为每个模型准备精度数据
    accuracies_by_model = []
    for _, quality_accuracy, _ in model_results:
        accuracies = [quality_accuracy.get(qid, (0, 0, 0.0))[2] for qid in all_quality_ids]
        accuracies_by_model.append(accuracies)
    
    # 创建图表（只有一个子图）
    fig, ax1 = plt.subplots(1, 1, figsize=(16, 6))
    
    # 各和弦质量的精度对比
    x = np.arange(len(quality_names))
    width = 0.8 / len(model_results)  # 柱状图宽度
    
    # 为每个模型分配颜色
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b']
    if len(model_results) > len(colors):
        # 如果模型数量超过颜色数量，使用colormap
        import matplotlib.cm as cm
        colormap = cm.get_cmap('tab20')
        colors = [colormap(i / len(model_results)) for i in range(len(model_results))]
    
    bars = []
    for i, (label, accuracies) in enumerate(zip(model_labels, accuracies_by_model)):
        offset = (i - len(model_results) / 2 + 0.5) * width
        bar = ax1.bar(x + offset, accuracies, width, label=label, 
                     color=colors[i], alpha=0.8, edgecolor='black', linewidth=0.5)
        bars.append(bar)
        
        # 在柱状图上添加数值标签
        for j, (bar_item, acc) in enumerate(zip(bar, accuracies)):
            if acc > 0:
                height = bar_item.get_height()
                ax1.text(bar_item.get_x() + bar_item.get_width()/2., height,
                        f'{acc:.3f}',
                        ha='center', va='bottom', fontsize=7, fontweight='bold')
    
    ax1.set_xlabel('Chord Quality', fontsize=12, fontweight='bold')
    ax1.set_ylabel('Accuracy', fontsize=12, fontweight='bold')
    ax1.set_title('Model Comparison - Quality Accuracy', fontsize=14, fontweight='bold', pad=15)
    ax1.set_xticks(x)
    ax1.set_xticklabels(quality_names, rotation=45, ha='right', fontsize=10)
    ax1.legend(loc='upper right', fontsize=10)
    ax1.grid(axis='y', alpha=0.3, linestyle='--')
    ax1.set_ylim([0, 1.0])
    
    plt.tight_layout()
    
    # 保存图片
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"\n图表已保存到: {save_path}")
    
    # 关闭图表以释放内存
    plt.close()
    
    # 打印汇总信息
    print(f"\n{'='*70}")
    print("模型对比汇总")
    print(f"{'='*70}")
    print(f"{'和弦质量':<15} ", end="")
    for label in model_labels:
        print(f"{label:<15} ", end="")
    print()
    print("-" * 70)
    
    for qid, qname in zip(all_quality_ids, quality_names):
        print(f"{qname:<15} ", end="")
        for accuracies in accuracies_by_model:
            idx = all_quality_ids.index(qid)
            acc = accuracies[idx]
            print(f"{acc:.4f}        ", end="")
        print()
    
    print(f"{'='*70}")


def compare_models(model_configs, fold=1, save_path=None):
    """
    对比多个模型的和弦质量精度
    
    Args:
        model_configs: 列表，每个元素为 (model_name, model_label)
        fold: 交叉验证的fold编号
        save_path: 保存图片的路径，如果为None则不保存
    """
    if len(model_configs) == 0:
        print("错误: 没有提供模型配置")
        return
    
    if len(model_configs) > 3:
        print(f"警告: 提供了 {len(model_configs)} 个模型，但建议最多3个模型进行对比")
    
    print(f"对比 {len(model_configs)} 个模型的和弦质量精度")
    print(f"Fold: {fold}")
    
    # 评估每个模型
    model_results = []
    for model_name, model_label in model_configs:
        if not os.path.exists(model_name):
            print(f"警告: 模型文件不存在: {model_name}")
            continue
        
        try:
            quality_accuracy, acqa = evaluate_model(model_name, model_label, fold=fold)
            if quality_accuracy:
                model_results.append((model_label, quality_accuracy, acqa))
        except Exception as e:
            print(f"评估模型 {model_label} 时出错: {e}")
            import traceback
            traceback.print_exc()
            continue
    
    if len(model_results) == 0:
        print("错误: 没有成功评估任何模型")
        return
    
    # 绘制对比图
    plot_models_comparison(model_results, save_path=save_path)


if __name__ == "__main__":
    import sys
    
    # 默认参数
    fold = 1
    
    # 从命令行参数获取fold
    if len(sys.argv) > 1:
        fold = int(sys.argv[1])
    
    # 定义三个模型配置
    # 格式: (model_name, model_label)
    # model_configs = [
    #     ("model/BTC_baseline1-17", "Baseline"),
    #     ("model/BTC_baseline1-12", "Expert for core chords"),
    #     ("btc_extended_chords_expert1-9", "Expert for extend chords"),
    #     ("btc_extended_chords_expert1-10", "Expert for complex chords")
    # ]
    model_configs = [
        ("model/BTC_baseline1-17", "Baseline"),
        ("btc_focal_loss1-13", "Focal Loss"),
        ("btc_focal_loss1-12", "Even Chance"),
        ("btc_student_temp1-13", "Our Method")
    ]

    # 可以根据需要修改模型配置
    # 例如：
    # model_configs = [
    #     ("model1_path", "Model 1"),
    #     ("model2_path", "Model 2"),
    #     ("model3_path", "Model 3"),
    # ]
    
    print(f"模型配置:")
    for model_name, model_label in model_configs:
        print(f"  {model_label}: {model_name}")
    
    # 创建输出目录
    output_dir = os.path.join("Datas/test", f"fold_{fold}")
    os.makedirs(output_dir, exist_ok=True)
    
    # 保存路径
    save_path = os.path.join(output_dir, "models_quality_accuracy_comparison_2.png")
    
    # 对比模型
    compare_models(model_configs, fold=fold, save_path=save_path)

