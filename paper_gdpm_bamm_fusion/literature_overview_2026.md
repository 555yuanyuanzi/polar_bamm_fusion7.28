# DCRP-Net 相关文献概览（更新至 2026 年 7 月）

本文献表围绕三条与 DCRP-Net 直接相关的技术线索整理：U 形网络跳连改造、可变形采样/卷积、条件特征调制。筛选原则是优先保留奠基工作、图像复原中的代表性应用，以及 2025--2026 年能够影响本文创新定位的最新工作。

## 1. 跳跃连接与编码器--解码器信息传播

| 年份 | 工作 | 核心设计 | 与 DCRP-Net 的关系 |
|---|---|---|---|
| 2015 | [U-Net](https://doi.org/10.1007/978-3-319-24574-4_28) | 将编码器高分辨率特征直接传给对应解码器阶段 | 建立同尺度跨阶段跳连的基本范式 |
| 2018 | [UNet++](https://doi.org/10.1007/978-3-030-00889-5_1) | 通过嵌套密集路径缩小编码器与解码器的语义差距 | 说明跳连不是只能直接相加或拼接 |
| 2019 | [Dynamic Scene Deblurring with Nested Skip Connections](https://openaccess.thecvf.com/content_CVPR_2019/html/Gao_Dynamic_Scene_Deblurring_With_Parameter_Selective_Sharing_and_Nested_Skip_CVPR_2019_paper.html) | 在去模糊子网络内部采用嵌套跳连改善特征流 | 与本文任务最接近的早期跳连改造之一 |
| 2021 | [MIMO-UNet](https://openaccess.thecvf.com/content/ICCV2021/html/Cho_Rethinking_Coarse-To-Fine_Approach_in_Single_Image_Deblurring_ICCV_2021_paper.html) | 使用非对称多尺度特征融合改善单图去模糊 | 关注多尺度信息交换，但不显式评估跳连兼容性 |
| 2021 | [DISCNet](https://openaccess.thecvf.com/content/CVPR2021/html/Feng_Removing_Diffraction_Image_Artifacts_in_Under-Display_Camera_via_Dynamic_Skip_CVPR_2021_paper.html) | 由 PSF 与输入内容条件化动态卷积，对多尺度跳连特征进行变换 | 与 RDSF 的“条件化跳连变换”最接近；区别是其依赖已知 PSF，本文使用编码器--解码器联合上下文 |
| 2024 | [UNet--](https://openaccess.thecvf.com/content/ACCV2024/html/Yin_UNet--_Memory-Efficient_and_Feature-Enhanced_Network_Architecture_based_on_U-Net_with_ACCV_2024_paper.html) | 压缩并重构跳连信息，降低跳连显存同时增强特征 | 说明跳连改造还涉及信息保留与效率，而非单纯融合算子 |
| 2025 | [DFPIR](https://openaccess.thecvf.com/content/CVPR2025/html/Tian_Degradation-Aware_Feature_Perturbation_for_All-in-One_Image_Restoration_CVPR_2025_paper.html) | 在跳连阶段以退化类型提示执行通道与注意力扰动 | 与本文都在跳连阶段控制退化特征；区别是 DFPIR 面向多任务类型路由，RDSF 面向单一运动模糊的局部兼容性 |
| 2026 | [DACG-IR](https://arxiv.org/abs/2605.01236) | 以多尺度退化上下文调节注意力、频域特征和空间--通道门控融合 | 与本文的退化调制和门控传播均相邻，但其重点是统一多退化恢复 |
| 2026 | [UniLDiff](https://openaccess.thecvf.com/content/CVPR2026/html/Cheng_UniLDiff_Unlocking_the_Power_of_Diffusion_Priors_for_All-in-One_Image_CVPR_2026_paper.html) | 在扩散 U-Net 中进行退化感知融合，并利用跳连编码特征路由解码器专家 | 进一步说明最新工作已开始联合解码状态和跳连线索；本文需强调轻量 CNN、同尺度可变形重采样和一致性残差校准 |

## 2. 可变形卷积与空间自适应采样

| 年份 | 工作 | 核心设计 | 与 DCRP-Net 的关系 |
|---|---|---|---|
| 2017 | [DCN](https://openaccess.thecvf.com/content_iccv_2017/html/Dai_Deformable_Convolutional_Networks_ICCV_2017_paper.html) | 为规则卷积采样点学习二维偏移 | RDSF 条件重采样的基础算子 |
| 2019 | [DCNv2](https://openaccess.thecvf.com/content_CVPR_2019/html/Zhu_Deformable_ConvNets_V2_More_Deformable_Better_Results_CVPR_2019_paper.html) | 在偏移之外加入调制掩码，控制每个采样点的贡献 | 与 RDSF 的偏移和调制掩码形式直接对应 |
| 2019 | [EDVR](https://openaccess.thecvf.com/content_CVPRW_2019/html/NTIRE/Wang_EDVR_Video_Restoration_With_Enhanced_Deformable_Convolutional_Networks_CVPRW_2019_paper.html) | 使用金字塔、级联可变形卷积进行跨帧特征对齐 | 展示可变形卷积在复原特征融合中的有效性，但属于视频跨帧对齐 |
| 2020 | [Spatially Variant Deconvolution for Deblurring](https://openaccess.thecvf.com/content_CVPR_2020/html/Yuan_Efficient_Dynamic_Scene_Deblurring_Using_Spatially_Variant_Deconvolution_Network_With_CVPR_2020_paper.html) | 从模糊特征预测调制可变形采样，并用光流辅助监督 | 与本文均利用可变形采样处理空间变化模糊；区别是其作用于主恢复/去卷积过程，RDSF只校准跳连信息 |
| 2022 | [PFAN](https://arxiv.org/abs/2203.14556) | 以级联引导的可变形模块完成视频去模糊的金字塔对齐 | 再次体现可变形采样的主要传统场景是跨帧几何对齐 |
| 2024 | [MISC](https://openaccess.thecvf.com/content/CVPR2024/html/Liu_Motion-adaptive_Separable_Collaborative_Filters_for_Blind_Motion_Deblurring_CVPR_2024_paper.html) | 预测运动流、掩码、核权重和偏移，进行空间差异化运动滤波 | 是当前最接近“运动自适应局部采样”的单图去模糊工作之一 |
| 2025 | [Scale-Adaptive Deformable Transformer](https://openaccess.thecvf.com/content/CVPR2025/html/He_A_Universal_Scale-Adaptive_Deformable_Transformer_for_Image_Restoration_across_Diverse_CVPR_2025_paper.html) | 结合尺度增强可变形卷积与可变形注意力，处理不同尺度和方向的结构化伪影 | 说明可变形算子已用于通用复原；本文不能把“在复原中使用可变形卷积”本身作为创新 |

## 3. FiLM、空间仿射与退化感知特征调制

| 年份 | 工作 | 核心设计 | 与 DCRP-Net 的关系 |
|---|---|---|---|
| 2018 | [FiLM](https://aaai.org/papers/11671-film-visual-reasoning-with-a-general-conditioning-layer/) | 由条件信息生成逐特征缩放和偏移 | BAMM 通道仿射调制的通用形式来源 |
| 2018 | [SFT](https://openaccess.thecvf.com/content_cvpr_2018/html/Wang_Recovering_Realistic_Texture_CVPR_2018_paper.html) | 根据语义概率图生成空间变化的仿射参数 | 说明仿射调制可以从通道扩展到空间位置 |
| 2019 | [AdaFM](https://openaccess.thecvf.com/content_CVPR_2019/html/He_Modulating_Image_Restoration_With_Continual_Levels_via_Adaptive_Feature_Modification_CVPR_2019_paper.html) | 以少量自适应特征修改层连续控制复原强度 | 将条件特征修改正式引入图像复原 |
| 2022 | [AirNet](https://openaccess.thecvf.com/content/CVPR2022/html/Li_All-in-One_Image_Restoration_for_Unknown_Corruption_CVPR_2022_paper.html) | 从输入学习全局退化表征并指导统一复原 | BAMM 同样不需要人工退化标签，但更关注单任务局部方向--扩散上下文 |
| 2023 | [PromptIR](https://proceedings.neurips.cc/paper_files/paper/2023/hash/e187897ed7780a579a0d76fd4a35d107-Abstract-Conference.html) | 使用可学习退化提示动态指导统一复原网络 | 代表提示驱动退化条件化路线 |
| 2023 | [SAFM](https://openaccess.thecvf.com/content/ICCV2023/html/Sun_Spatially-Adaptive_Feature_Modulation_for_Efficient_Image_Super-Resolution_ICCV_2023_paper.html) | 聚合多尺度表征并进行动态空间调制 | 与 BAMM 的空间门控相邻，但不针对运动模糊方向线索 |
| 2025 | [AdaIR](https://openreview.net/forum?id=M5t0WvjfCg) | 通过频率挖掘和调制适应多类退化 | 代表 2025 年频率调制型统一复原 |
| 2025 | [DFPIR](https://openaccess.thecvf.com/content/CVPR2025/html/Tian_Degradation-Aware_Feature_Perturbation_for_All-in-One_Image_Restoration_CVPR_2025_paper.html) | 以退化类型提示执行通道和注意力维度的特征扰动 | 与通道调制相邻，但目标是缓解多任务干扰 |
| 2025 | [MOERL](https://openaccess.thecvf.com/content/ICCV2025/html/Wang_MOERL_When_Mixture-of-Experts_Meet_Reinforcement_Learning_for_Adverse_Weather_Image_ICCV_2025_paper.html) | 构建通道调制和空间调制专家并进行动态路由 | 说明通道--空间联合调制已较常见，BAMM 的差异应落在任务特定的方向基组与块内条件生成 |
| 2026 | [DACG-IR](https://arxiv.org/abs/2605.01236) | 从输入统计产生多尺度退化上下文并调节多类特征操作 | 与本文最接近的近期退化上下文门控工作 |
| 2026 | [UniLDiff](https://openaccess.thecvf.com/content/CVPR2026/html/Cheng_UniLDiff_Unlocking_the_Power_of_Diffusion_Priors_for_All-in-One_Image_Restoration_CVPR_2026_paper.html) | 以退化感知融合和自适应调制引导扩散去噪 | 说明 2026 年的调制研究已扩展到生成式统一复原 |

## 4. 对 DCRP-Net 创新定位的结论

不宜单独声称下列内容为创新：

- 在图像复原中使用可变形卷积；
- 对中间特征进行通道仿射或空间门控；
- 对 U-Net 跳连进行动态加权；
- 使用水平/垂直卷积建立方向归纳偏置。

更稳健的组合式创新边界是：

1. **任务和作用位置明确。** 面向单幅运动去模糊，将块内局部表征和编码器--解码器同尺度跳连视为两条互补的信息路径，而非设计新的通用骨干。
2. **BAMM 的差异。** 从当前中间特征提取水平、垂直和二维扩散响应，以分支响应驱动的 Softmax 选择构成局部模糊条件，再联合通道仿射和空间门控校准块内特征；它不依赖退化类别、文本提示或额外传感器。
3. **RDSF 的差异。** 由解码状态和编码跳连的联合上下文预测可变形采样参数，并用跨阶段兼容性门控控制残差式细节修正；它不是跨帧对齐，也不声称输出经过概率校准的不确定性。
4. **论文措辞边界。** 使用“条件重采样”“同尺度跨阶段跳连校准”“兼容性门控”和“残差式细节修正”，避免使用“恢复真实运动轨迹”“严格几何对齐”或“完全阻断不可靠特征”等过强表述。

