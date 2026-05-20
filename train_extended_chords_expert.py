"""
训练扩展和弦专家模型的示例脚本
- 早期训练阶段：模型充分学习核心和弦特征
- 随着训练进行：逐渐增加扩展和弦的权重
- 使用加权损失函数：Loss(x_i) = (C_q_max / C_q)^(γ*(e-1)/(E-1)) × H(y_i, p(y|x_i;θ))

使用方法:
    python train_extended_chords_expert.py
"""

import sys
import os

# 添加base目录到路径
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'base'))

from training import TrainBTC_ExtendedChordsExpert

if __name__ == "__main__":
    # 训练扩展和弦专家模型
    # 使用课程学习策略，逐渐增加扩展和弦的权重
    
    # 参数说明:
    # epoch: 训练轮数
    # savefile: 模型保存文件名前缀
    # fold: 交叉验证的fold编号 (1-5)
    # gamma: 超参数，控制权重增长速度，默认0.3
    #        - gamma越大，扩展和弦权重增长越快
    #        - gamma=0时，所有和弦权重相同（无课程学习）
    #        - gamma>0时，早期阶段核心和弦权重高，后期扩展和弦权重逐渐增加
    
    print("=" * 70)
    print("训练扩展和弦专家模型（课程学习策略）")
    print("早期训练阶段：模型充分学习核心和弦特征")
    print("随着训练进行：逐渐增加扩展和弦的权重")
    print("=" * 70)
    
    # 训练fold 1的专家模型
    TrainBTC_ExtendedChordsExpert(
        epoch=15,
        savefile="model/BTC_CL",
        fold=1,
        gamma=0.3  # 权重增长速度参数，可根据需要调整
    )
    
    # 如果需要训练其他fold，可以取消注释下面的代码
    # for fold in range(1, 6):
    #     print(f"\n训练 fold {fold} 的扩展和弦专家模型...")
    #     training.TrainBTC_ExtendedChordsExpert(
    #         epoch=100,
    #         savefile="btc_extended_chords_expert",
    #         fold=fold,
    #         gamma=0.3
    #     )







