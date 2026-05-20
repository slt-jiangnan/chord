"""
绘制三个模型在不同epoch时的WCSR（总体精度）和ACQA变化趋势图
"""

import os
import sys
import glob
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

# 导入必要的模块
import estimation
from evaluate_quality_accuracy import evaluate_quality_accuracy


def get_epoch_from_model_name(model_name):
    """从模型文件名中提取epoch编号"""
    try:
        parts = os.path.basename(model_name).split('-')
        if len(parts) >= 2:
            epoch = int(parts[-1])
            return epoch
    except:
        pass
    return None


def find_model_files(model_prefix, max_epoch=9):
    """查找所有匹配的模型文件"""
    pattern = model_prefix + "*"
    all_files = glob.glob(pattern)
    
    model_files = []
    for file_path in all_files:
        if os.path.isdir(file_path):
            continue
        
        epoch = get_epoch_from_model_name(file_path)
        if epoch is not None and epoch <= max_epoch:
            model_files.append((epoch, file_path))
    
    model_files.sort(key=lambda x: x[0])
    return model_files


def _est_with_custom_dir(fold=1, model_name='', output_dir=None):
    """使用自定义输出目录进行预测"""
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
        
        if output_dir is None:
            path_estfile = os.path.join("Datas/test/" + f"fold_{fold}/lab/" + f_feat_name + ".lab")
        else:
            path_estfile = os.path.join(output_dir, f_feat_name + ".lab")
        
        os.makedirs(os.path.dirname(path_estfile), exist_ok=True)
        labfile = open(path_estfile, "w")
        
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


def evaluate_model_epoch(model_path, fold=1):
    """评估单个epoch的模型，返回WCSR和ACQA"""
    # 创建唯一的输出目录
    model_name = os.path.basename(model_path)
    safe_name = model_name.replace(" ", "_").replace("-", "_")
    est_lab_dir = os.path.join("Datas/test", f"fold_{fold}", f"lab_{safe_name}")
    os.makedirs(est_lab_dir, exist_ok=True)
    
    # 进行预测
    _est_with_custom_dir(fold=fold, model_name=model_path, output_dir=est_lab_dir)
    
    # 评估质量精度
    quality_accuracy, acqa = evaluate_quality_accuracy(fold=fold, est_lab_dir=est_lab_dir)
    
    # 计算WCSR（总体精度）
    if quality_accuracy:
        total_correct = sum(correct for _, (correct, _, _) in quality_accuracy.items())
        total_frames = sum(total for _, (_, total, _) in quality_accuracy.items())
        wcsr = total_correct / total_frames if total_frames > 0 else 0.0
    else:
        wcsr = 0.0
        acqa = 0.0
    
    return wcsr, acqa


def plot_models_wcsr_acqa_trend(model_configs, fold=1, max_epoch=9, save_path=None):
    """绘制三个模型在不同epoch时的WCSR和ACQA变化趋势图"""
    print(f"Comparing {len(model_configs)} models: WCSR and ACQA trends")
    print(f"Fold: {fold}, Max Epoch: {max_epoch}")
    
    # 收集所有模型的数据
    all_model_data = {}
    
    for model_prefix, model_label in model_configs:
        print(f"\n{'='*70}")
        print(f"Processing model: {model_label}")
        print(f"Model prefix: {model_prefix}")
        print(f"{'='*70}")
        
        # 查找该模型的所有epoch文件
        model_files = find_model_files(model_prefix, max_epoch=max_epoch)
        
        if not model_files:
            print(f"Warning: No matching model files found: {model_prefix}*")
            continue
        
        print(f"Found {len(model_files)} model files")
        
        # 评估每个epoch
        epochs = []
        wcsr_values = []
        acqa_values = []
        
        for epoch, model_path in model_files:
            if not os.path.exists(model_path):
                print(f"Warning: Model file does not exist: {model_path}")
                continue
            
            try:
                print(f"Evaluating epoch {epoch}...")
                wcsr, acqa = evaluate_model_epoch(model_path, fold=fold)
                epochs.append(epoch)
                wcsr_values.append(wcsr)
                acqa_values.append(acqa)
                print(f"  Epoch {epoch}: WCSR={wcsr:.4f}, ACQA={acqa:.4f}")
            except Exception as e:
                print(f"Error evaluating model {model_path}: {e}")
                import traceback
                traceback.print_exc()
                continue
        
        if epochs:
            all_model_data[model_label] = {
                'epochs': epochs,
                'wcsr': wcsr_values,
                'acqa': acqa_values
            }
            print(f"Successfully evaluated {len(epochs)} epochs")
    
    if not all_model_data:
        print("Error: No models were successfully evaluated")
        return
    
    # 绘制图表
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10))
    
    # 定义颜色（使用RGB元组，确保颜色正确显示）
    colors = [
        (0.12, 0.47, 0.71),  # 蓝色
        (1.0, 0.50, 0.05),   # 橙色
        (0.17, 0.63, 0.17),  # 绿色
    ]
    markers = ['o', 's', '^']
    linestyles = ['-', '-', '-']  # 所有线条都使用实线
    
    # 计算动态y轴范围
    all_wcsr_values = []
    all_acqa_values = []
    for data in all_model_data.values():
        all_wcsr_values.extend(data['wcsr'])
        all_acqa_values.extend(data['acqa'])
    
    # 计算WCSR的y轴范围
    if all_wcsr_values:
        wcsr_min = min(all_wcsr_values)
        wcsr_max = max(all_wcsr_values)
        wcsr_range = wcsr_max - wcsr_min
        # 如果范围很小，放大显示范围
        if wcsr_range < 0.05:
            wcsr_padding = max(0.02, wcsr_range * 0.3)
        else:
            wcsr_padding = wcsr_range * 0.1
        wcsr_ylim_min = max(0, wcsr_min - wcsr_padding)
        wcsr_ylim_max = min(1.0, wcsr_max + wcsr_padding)
    else:
        wcsr_ylim_min = 0
        wcsr_ylim_max = 1.0
    
    # 计算ACQA的y轴范围
    if all_acqa_values:
        acqa_min = min(all_acqa_values)
        acqa_max = max(all_acqa_values)
        acqa_range = acqa_max - acqa_min
        # 如果范围很小，放大显示范围
        if acqa_range < 0.05:
            acqa_padding = max(0.02, acqa_range * 0.3)
        else:
            acqa_padding = acqa_range * 0.1
        acqa_ylim_min = max(0, acqa_min - acqa_padding)
        acqa_ylim_max = min(1.0, acqa_max + acqa_padding)
    else:
        acqa_ylim_min = 0
        acqa_ylim_max = 1.0
    
    # 第一个子图：WCSR趋势
    for i, (model_label, data) in enumerate(all_model_data.items()):
        epochs = data['epochs']
        wcsr_values = data['wcsr']
        
        if epochs and wcsr_values:
            color = colors[i % len(colors)]
            marker = markers[i % len(markers)]
            linestyle = linestyles[i % len(linestyles)]
            
            ax1.plot(epochs, wcsr_values, 
                    marker=marker, 
                    linewidth=3, 
                    markersize=10,
                    linestyle=linestyle,
                    label=model_label, 
                    color=color,
                    markerfacecolor=color,
                    markeredgecolor=color,
                    markeredgewidth=2,
                    alpha=0.9)
    
    ax1.set_xlabel('Epoch', fontsize=12, fontweight='bold')
    ax1.set_ylabel('WCSR (Weighted Chord Symbol Recall)', fontsize=12, fontweight='bold')
    ax1.set_title('Model Comparison - WCSR Trend', fontsize=14, fontweight='bold', pad=15)
    ax1.legend(loc='best', fontsize=11, framealpha=0.9)
    ax1.grid(True, alpha=0.3, linestyle='--')
    ax1.set_ylim([wcsr_ylim_min, wcsr_ylim_max])
    ax1.xaxis.set_major_locator(plt.MultipleLocator(1))
    ax1.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'{int(x)}'))
    
    # 第二个子图：ACQA趋势
    for i, (model_label, data) in enumerate(all_model_data.items()):
        epochs = data['epochs']
        acqa_values = data['acqa']
        
        if epochs and acqa_values:
            color = colors[i % len(colors)]
            marker = markers[i % len(markers)]
            linestyle = linestyles[i % len(linestyles)]
            
            ax2.plot(epochs, acqa_values, 
                    marker=marker, 
                    linewidth=3, 
                    markersize=10,
                    linestyle=linestyle,
                    label=model_label, 
                    color=color,
                    markerfacecolor=color,
                    markeredgecolor=color,
                    markeredgewidth=2,
                    alpha=0.9)
    
    ax2.set_xlabel('Epoch', fontsize=12, fontweight='bold')
    ax2.set_ylabel('ACQA (Average Chord Quality Accuracy)', fontsize=12, fontweight='bold')
    ax2.set_title('Model Comparison - ACQA Trend', fontsize=14, fontweight='bold', pad=15)
    ax2.legend(loc='best', fontsize=11, framealpha=0.9)
    ax2.grid(True, alpha=0.3, linestyle='--')
    ax2.set_ylim([acqa_ylim_min, acqa_ylim_max])
    ax2.xaxis.set_major_locator(plt.MultipleLocator(1))
    ax2.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'{int(x)}'))
    
    plt.tight_layout()
    
    # 保存图片
    if save_path:
        if not save_path.endswith('.png'):
            save_path = save_path.replace('.jpg', '.png').replace('.jpeg', '.png')
        plt.savefig(save_path, dpi=300, bbox_inches='tight', format='png', facecolor='white')
        print(f"\nChart saved to: {save_path}")
    
    plt.close()
    
    # 打印汇总信息
    print(f"\n{'='*70}")
    print("Model Comparison Summary")
    print(f"{'='*70}")
    for model_label, data in all_model_data.items():
        print(f"\n{model_label}:")
        print(f"  Epochs: {data['epochs']}")
        print(f"  WCSR:   {[f'{v:.4f}' for v in data['wcsr']]}")
        print(f"  ACQA:   {[f'{v:.4f}' for v in data['acqa']]}")


if __name__ == "__main__":
    import sys
    
    # 默认参数
    fold = 1
    max_epoch = 14  # 前15个epoch（0-14）
    
    # 从命令行参数获取
    if len(sys.argv) > 1:
        fold = int(sys.argv[1])
    if len(sys.argv) > 2:
        max_epoch = int(sys.argv[2])
    
    # 定义三个模型配置
    model_configs = [
        ("btc_student_temp1-", "Our Method"),
        ("btc_focal_loss1-", "Focal Loss"),
        ("btc_with_augmentation1-", "Baseline"),
    ]
    
    print(f"Model configurations:")
    for model_prefix, model_label in model_configs:
        print(f"  {model_label}: {model_prefix}*")
    
    # 创建输出目录
    output_dir = os.path.join("Datas/test", f"fold_{fold}")
    os.makedirs(output_dir, exist_ok=True)
    
    # 保存路径
    save_path = os.path.join(output_dir, "models_wcsr_acqa_trend.png")
    
    # 绘制趋势图
    plot_models_wcsr_acqa_trend(
        model_configs=model_configs,
        fold=fold,
        max_epoch=max_epoch,
        save_path=save_path
    )

