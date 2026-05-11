# 论文清单综合研读报告

## 执行摘要

我依据你上传清单中的 22 篇论文，按“原始论文页/官方会议页/出版社页优先”的原则，整理出一份可直接用于课程作业写作的中文综述表。整体上，这份清单横跨四条明显主线：一是从传统几何管线走向前馈式三维重建大模型（如 MVSNet → DUSt3R/Spann3R/VGGT）；二是以 3D Gaussian Splatting 为中心的新场景表示、重建与 SLAM；三是“任务向量/模型编辑”从经验方法向理论、稳定性与公平性扩展；四是自监督学习在视觉表征和病理分析中的落地。citeturn0view0turn0view1turn11view0turn7view1turn2view1turn2view0turn14view0turn8view1

若你后续要把这份材料扩展成课程报告，最容易形成高分叙事的写法不是“逐篇流水账”，而是围绕三组对比来写：**表示形式如何变化**（cost volume / SDF / pointmap / Gaussian）、**测试时优化是否被前馈网络取代**、以及**模型编辑是否从“能调”走向“可证、可控、可公平”**。就课程可写性而言，DUSt3R、VGGT、3DGS、Editing Models with Task Arithmetic、AlphaEdit、HPL（病理）这几篇最适合作为主分析对象，因为它们都同时具备清晰问题定义、方法创新和可讨论的局限。citeturn1view0turn17view3turn15view0turn7view1turn2view0turn22view0

本清单里我还按原始来源更正了少数元数据：例如 **3D Reconstruction with Spatial Memory** 对应的是 **3DV 2025**，而 **On Fairness of Task Arithmetic** 对应 **ICLR 2026**，不是表格里原先的错误年份。citeturn4search14turn4search18turn4search12turn4search8

## 研究范围与取材说明

本报告的摘要、方法、实验与结果，优先来自原论文摘要页、arXiv 页面、CVF Open Access、OpenReview、Nature Communications 等官方来源；对近两年的部分论文，我额外参考了 HTML 版正文中的实验段落以补足数据集、指标和关键数值。对于能打开完整官方页面并看到摘要/实验摘要的条目，我给出“高”置信度；若只能基于摘要页或项目页抓取有限信息，或局限性部分需要结合论文定位进行合理推断，则标为“中”。citeturn24search0turn24search3turn2view0turn14view0turn12view0

Markdown 表中“完整引文”尽量按 APA 风格压缩呈现；极长作者列表采用 **APA 式省略号写法**，以保证可读性。CSV 文件则已单独生成，便于你后续继续筛改或导入表格软件。

## 跨论文主题比较与趋势判断

从三维视觉这条线看，研究重心清晰地从“显式几何优化 + 多阶段管线”转向“统一表示 + 前馈预测”。MVSNet 仍以 cost volume 为核心，NeuS 用 SDF 修正体渲染偏差，DUSt3R 则通过 pointmap 回归绕开相机先验，VGGT 更进一步把相机、深度、点图和点跟踪统一为单一前馈 Transformer 的多头输出。与此同时，3DGS 把场景表示从神经场的隐式网络转到可光栅化的显式高斯表示，使实时渲染、在线 SLAM 与多模态融合迅速成为后续热点。citeturn0view0turn5view0turn1view0turn17view3turn15view0turn20view0turn9view1

从模型编辑这条线看，研究在短时间内经历了一个很完整的演化链条：**Editing Models with Task Arithmetic** 先提出“任务向量”经验范式；**Task Arithmetic in the Tangent Space** 解释其与权重可分性、NTK 结构的关系；**When is Task Vector Provably Effective** 继续给出非线性 Transformer 中的泛化保证；**AlphaEdit** 把焦点放到“编辑时怎样少破坏旧知识”；**On Fairness of Task Arithmetic** 则将公平性正式纳入任务向量讨论。也就是说，这一方向已经从“现象成立”推进到“何时成立、怎样更稳、是否更公平”。citeturn7view1turn8view0turn2view1turn2view0turn3view0

一个同样重要但更容易被忽视的趋势，是**自监督学习的解释性转向**。DINO 证明自监督 ViT 会涌现出更强的结构性视觉表征；HPL 则把这种表征学习真正落到病理发现任务里，形成“无标签发现形态表型—再做临床/分子关联”的解释性闭环。这说明自监督学习的价值，已经不只是“少标注也能训练”，而是“可以先发现模式，再组织知识”。citeturn8view1turn22view0

这一组论文也暴露出三个值得写在作业“future work”里的空缺。第一，很多最新三维方法虽然前馈很强，但仍在最佳精度上依赖 BA、已知位姿或高质量生成先验，说明“完全去优化、去标定”的目标尚未真正完成。第二，3DGS 系列方法在实时性上突破很大，但对动态场景、外推区域、分辨率/显存限制和多传感器标定的依赖依然突出。第三，任务向量研究虽然已经开始讨论理论与公平性，但仍主要停留在分类或受控编辑环境，对开放式生成模型的长期行为与安全性仍缺统一评价框架。citeturn17view3turn18view2turn19view3turn9view1turn3view0turn2view1

## 论文汇总表

| 论文 | 完整引文 | DOI/链接 | 研究问题/目标 | 方法 | 数据集或实验设置 | 关键结果/发现 | 主要贡献 | 局限/弱点 | 一句话总结 | 置信度 | 预计时间 | 来源 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| MVSNet: Depth Inference for Unstructured Multi-view Stereo | Yao, Y., Luo, Z., Li, S., Fang, T., & Quan, L. (2018). *MVSNet: Depth Inference for Unstructured Multi-view Stereo*. ECCV 2018. | arXiv:1804.02505 | 在非结构化多视图中端到端推断深度图 | CNN 特征 + 可微单应性映射构建 3D cost volume + 3D 卷积回归与细化 | DTU；Tanks and Temples 无微调泛化 | DTU 上显著超当时 SOTA，且更快；T&T 上也取得领先 | 奠定学习式 MVS 的 cost-volume 范式 | 依赖已知相机；3D cost volume 显存开销大 | 经典学习式 MVS 基线，适合解释 cost volume 思想 | 高 | 35 分钟 | citeturn0view0turn24search10 |
| NeuS: Learning Neural Implicit Surfaces by Volume Rendering for Multi-view Reconstruction | Wang, P., Liu, L., Liu, Y., Theobalt, C., Komura, T., & Wang, W. (2021). *NeuS*. NeurIPS 2021. | arXiv:2106.10689 | 从 2D 多视角高保真恢复表面，同时避免传统神经表面法的偏差与 mask 依赖 | SDF 零水平集 + 一阶无偏体渲染公式训练神经 SDF | DTU、BlendedMVS | 在两套基准上优于当时 SOTA，复杂自遮挡和薄结构更明显 | 统一 NeRF 式可优化性与 SDF 式几何精度 | 离线优化重、面向静态场景、对视图覆盖敏感 | 神经表面重建里非常代表性的“NeRF+SDF”工作 | 高 | 45 分钟 | citeturn5view0turn24search1 |
| DUSt3R: Geometric 3D Vision Made Easy | Wang, S., Leroy, V., Cabon, Y., Chidlovskii, B., & Revaud, J. (2024). *DUSt3R*. CVPR 2024. | arXiv:2312.14132 | 在无相机内外参先验下直接做稠密 3D 重建 | 将两视图重建表述为 pointmap 回归；Transformer；多图用全局对齐融合 | 训练用多类公开 3D 数据；评测覆盖 DTU、T&T、ETH3D、深度/位姿任务 | 在单目/多视图深度和相对位姿上刷新多项 SOTA | 提出 pointmap 表示，统一深度、匹配、相机与重建 | 多图仍需全局对齐；极大场景与极高精度下仍可能受限 | 把传统“先估相机再重建”改成“先回归 3D 再反推几何” | 高 | 45 分钟 | citeturn0view1turn1view0turn24search3 |
| 3D Reconstruction with Spatial Memory | Wang, H., & Agapito, L. (2025). *3D Reconstruction with Spatial Memory*. 3DV 2025. | arXiv:2408.16061 | 去掉 DUSt3R 式多图全局对齐，做更在线的全局点图重建 | Spann3R；DUSt3R 预训练 + 外部 spatial memory + 全局坐标点图预测 | 在部分数据集微调，并在未见数据集上测试有序/无序图像重建 | 具竞争力的质量与泛化能力，可实时处理有序图像集 | 用空间记忆替代测试时优化对齐 | 实验细节公开不如成熟长文充分；较依赖 DUSt3R 先验 | 是 DUSt3R 向在线/增量重建前进的重要续作 | 中 | 35 分钟 | citeturn5view1turn4search14turn4search18 |
| VGGT: Visual Geometry Grounded Transformer | Wang, J., Chen, M., Karaev, N., Vedaldi, A., Rupprecht, C., & Novotny, D. (2025). *VGGT*. CVPR 2025. | arXiv:2503.11651 | 用单个前馈网络同时预测场景全部关键 3D 属性 | 大型 Transformer；DINO token；联合预测相机、深度、点图、点跟踪 | 训练汇集 Co3Dv2、BlendMVS、DL3DV、MegaDepth、ScanNet、Replica 等；评测 IMC、DTU、ETH3D、ScanNet-1500 | IMC 上前馈 AUC@10=71.26 且 0.2 秒/场景；加 BA 后 AUC@10=84.91；DTU/ETH3D 也明显优于 DUSt3R/MASt3R | 把 3D 视觉多个核心任务统一成一个前馈大模型 | 训练成本高、依赖大量 3D 标注；最佳精度仍受益于 BA | 代表 3D 视觉向基础模型/统一模型演化的方向 | 高 | 45 分钟 | citeturn6view0turn16view0turn17view0turn17view2turn17view3 |
| DepthSplat: Connecting Gaussian Splatting and Depth | Xu, H., Peng, S., Wang, F., Blum, H., Barath, D., Geiger, A., & Pollefeys, M. (2025). *DepthSplat*. CVPR 2025. | arXiv:2410.13862 | 打通深度估计与 Gaussian Splatting 的双向协同 | 预训练单目深度特征增强多视图深度；再用 3DGS 渲染损失做无监督深度预训练 | ScanNet、RealEstate10K、DL3DV；还分析 TartanAir、KITTI、ScanNet 迁移 | 同时在深度和 NVS 上达到 SOTA；RealEstate10K 2 视图 PSNR 27.44；12 视图重建 0.6 秒 | 证明深度与 3DGS 可互相增强，而非孤立研究 | 当前仍要求输入相机位姿；训练链条复杂 | 是“深度模型”和“3DGS 模型”真正接起来的一篇关键论文 | 高 | 40 分钟 | citeturn6view1turn18view0turn18view1turn18view2 |
| Taming Video Diffusion Prior with Scene-Grounding Guidance for 3D Gaussian Splatting from Sparse Inputs | Zhong, Y., Li, Z., Chen, D. Z., Hong, L., & Xu, D. (2025). *Taming Video Diffusion Prior…*. CVPR 2025. | arXiv:2503.05082 | 解决稀疏输入 3DGS 的外推与遮挡问题 | 视频扩散补视角 + scene-grounding guidance + 轨迹初始化 + 定制 3DGS 优化 | Replica + ScanNet++ 组成的稀疏输入 benchmark；PSNR/SSIM/LPIPS | 在 Replica/ScanNet++ 上分别提升超过 3.5 dB / 2.5 dB PSNR，并达到 SOTA | 把生成式先验真正变成稀疏场景补全工具 | 显存限制导致生成分辨率低、上采样会过平滑；流程偏重 | 是“生成式先验服务三维重建”的很强范例 | 高 | 40 分钟 | citeturn7view0turn19view0turn19view2turn19view3 |
| Editing Models with Task Arithmetic | Ilharco, G., Ribeiro, M. T., Wortsman, M., Gururangan, S., Schmidt, L., Hajishirzi, H., & Farhadi, A. (2023). *Editing Models with Task Arithmetic*. ICLR 2023. | arXiv:2212.04089 | 不重新训练而直接改变预训练模型行为 | 定义 task vector = 微调后权重 − 预训练权重；做加法、减法、类比 | 覆盖多个模型、模态和任务，比较 addition/negation/analogy | 可同时改善多任务；负向向量可忘掉目标任务；类比组合可零样本迁移 | 提出任务向量这一基础范式 | 原始工作以经验结论为主，理论不足；可加性并非总成立 | 任务向量方向的奠基论文 | 高 | 35 分钟 | citeturn7view1 |
| Task Arithmetic in the Tangent Space: Improved Editing of Pre-Trained Models | Ortiz-Jimenez, G., Favero, A., & Frossard, P. (2023). *Task Arithmetic in the Tangent Space*. NeurIPS 2023. | arXiv:2305.12827 | 解释任务向量为何有效，并寻找更稳的编辑空间 | 用 NTK/切空间线性化执行 task arithmetic；分析 weight disentanglement | 视觉-语言模型与多个 task arithmetic 基准 | 切空间微调显著增强 disentanglement，并提升多基准表现 | 给出任务向量的理论/经验解释，提出更有效实现路径 | NTK 线性化工程复杂度高；结论仍依赖特定模型与任务 | 从“经验可用”迈向“机理可解释”的关键一步 | 高 | 45 分钟 | citeturn8view0 |
| When is Task Vector Provably Effective for Model Editing? A Generalization Analysis of Nonlinear Transformers | Li, H., Zhang, Y., Zhang, S., Wang, M., Liu, S., & Chen, P.-Y. (2025). *When is Task Vector Provably Effective…*. ICLR 2025 Oral. | arXiv:2504.10957 | 给出非线性 Transformer 中任务向量有效性的理论条件 | 在概念学习设定下证明 task addition、negation 和 OOD 系数选择的泛化保证；并验证低秩近似也成立 | 理论主线是概念性二分类；实证验证用 Phi-1.5 的 machine unlearning | 给出该方向首个非线性 Transformer 理论刻画，并与实际 LLM 任务趋势一致 | 把 task vector 问题正式推进到“可证明”层面 | 理论环境较理想；实践验证范围仍有限 | 这篇最适合写作业中的“理论基础/为什么成立”部分 | 高 | 50 分钟 | citeturn2view1 |
| AlphaEdit: Null-Space Constrained Knowledge Editing for Language Models | Fang, J., Jiang, H., Wang, K., Ma, Y., Jie, S., Wang, X., He, X., & Chua, T.-S. (2025). *AlphaEdit*. ICLR 2025 Oral. | arXiv:2410.02355 | 在知识编辑时尽量不破坏要保留的知识 | 将编辑扰动投影到 preserved knowledge 的 null space，再作用到参数 | 在 LLaMA3、GPT2-XL、GPT-J 等模型上增强多种 locating-then-editing 方法 | 平均性能提升 36.7%，尤其缓解顺序编辑时的知识干扰 | 把“编辑新知而尽量不伤旧知”变成明确的线性约束问题 | 依赖 preserved knowledge 子空间估计；主要增强定位-编辑法 | 是知识编辑“稳定性”讨论里非常值得单独分析的一篇 | 高 | 40 分钟 | citeturn2view0 |
| On Fairness of Task Arithmetic: The Role of Task Vectors | Naganuma, H., Yoshida, K., Gomezjurado Gonzalez, L., Horie, T., Naraki, Y., & Shimizu, R. (2026). *On Fairness of Task Arithmetic*. ICLR 2026. | arXiv:2505.24262 | 研究 task arithmetic 对群体公平性的影响与可调控性 | 与 FFT、LoRA 比较；用 Demographic Parity、Equalized Odds 等公平指标；分析 subgroup-specific task vector 合并 | 多个语言模型与二分类文本/图像公平分类数据 | 在保持竞争准确率同时，可减少不公平差异；子群向量合并可调节公平—准确率权衡 | 公平性首次被系统纳入任务向量研究 | 目前主要在标准二分类公平设定内；对开放式生成外推有限 | 说明任务向量研究已经进入“负责任应用”阶段 | 中 | 35 分钟 | citeturn3view0turn4search12turn4search8 |
| Mapping the landscape of histomorphological cancer phenotypes using self-supervised learning on unannotated pathology slides | Quiros, A. C., Coudray, N., Yeaton, A., Yang, X., Liu, B., Le, H., ... Yuan, K. (2024). *Mapping the landscape…*. *Nature Communications*, 15, 4596. | DOI 10.1038/s41467-024-48666-7 | 无需专家标注，从病理切片中自动发现可解释的组织形态学表型 | HPL：WSI 切块 → Barlow Twins 自监督学习 → Leiden 社区发现形成 HPC → 组成向量做 Cox/Logistic 分析 | 以肺腺癌 WSI 为主，并扩展到多癌种；分析生存、亚型、增长模式和免疫转录组关联 | 表型簇可形成 HP-Atlas，并与患者生存、组织学类型和免疫表型显著对齐 | 把“无监督表型发现—临床/分子关联”做成完整可解释框架 | 仍需病理专家解释簇语义；跨机构域偏移仍是风险 | 这篇很适合写“自监督学习如何真正服务医学解释” | 高 | 50 分钟 | citeturn14view0turn22view0 |
| Emerging Properties in Self-Supervised Vision Transformers | Caron, M., Touvron, H., Misra, I., Jégou, H., Mairal, J., Bojanowski, P., & Joulin, A. (2021). *Emerging Properties in Self-Supervised Vision Transformers*. ICCV 2021. | arXiv:2104.14294 | 研究自监督是否让 ViT 产生区别于卷积网络和监督训练的新表征性质 | 提出 DINO 自蒸馏框架；强调 momentum teacher、multi-crop、小 patch | ImageNet 线性评估、k-NN 分类，并观察显式语义分割性质 | 小型 ViT k-NN 达 78.3%；ViT-Base 线性评估 80.1%；自监督 ViT 自然呈现语义分割结构 | 证明 ViT 与自监督高度协同，奠定 DINO 系列基础 | 计算需求高；与后续 DINOv2/v3 有代际差异 | 这篇不仅是方法论文，也是“表征如何涌现”的论文 | 高 | 45 分钟 | citeturn8view1turn24search0 |
| Hyper-Connections | Zhu, D., Huang, H., Huang, Z., Zeng, Y., Mao, Y., Wu, B., Min, Q., & Zhou, X. (2025). *Hyper-Connections*. ICLR 2025 Poster. | arXiv:2409.19606 | 缓解深层网络中残差连接的梯度消失/表征塌缩两难 | 用动态连接强度和层间重排替代固定残差相加 | 重点评估 LLM 预训练（dense/sparse）与视觉任务 | 比标准残差连接有显著改进 | 从最基础的信息流结构层面提出新的连接机制 | 比普通残差更复杂；公开摘要的实验细节有限 | 如果你想写“基础架构改动为何会大幅影响训练”，这篇很合适 | 中 | 35 分钟 | citeturn3view1turn4search0turn4search11 |
| Attention Residuals | Kimi Team, Chen, G., Zhang, Y., Su, J., Xu, W., Pan, S., ... Zhou, X. (2026). *Attention Residuals*. arXiv preprint. | arXiv:2603.15031 | 解决 PreNorm 残差固定累加带来的深层信息稀释 | 对前序层输出做 softmax attention；并提出 Block AttnRes 以降低内存/通信开销 | 跨模型规模 scaling-law；集成到 Kimi Linear，在 1.4T token 上预训练并做下游评测 | 改进随规模稳定；缓解 hidden-state 增长，提升全部评测任务 | 把“残差聚合”从固定规则改成内容相关选择 | 目前是技术报告；独立复现仍少；全量版本开销较大 | 是残差连接研究从“固定相加”迈向“可选择聚合”的代表作 | 中 | 35 分钟 | citeturn23view0 |
| Rapid identification of pathogenic bacteria using Raman spectroscopy and deep learning | Ho, C.-S., Jean, N., Hogan, C. A., Blackmon, L., Jeffrey, S. S., Holodniy, M., Banaei, N., Saleh, A. A. E., Ermon, S., & Dionne, J. (2019). *Rapid identification of pathogenic bacteria using Raman spectroscopy and deep learning*. *Nature Communications*, 10, 4927. | DOI 10.1038/s41467-019-12898-9 | 用拉曼光谱实现快速病原菌识别和治疗判断 | 25 层一维残差 CNN，对低 SNR 单细胞拉曼谱做菌株分类、治疗分组与 MRSA/MSSA 判别 | 60,000 条参考光谱（30 类）；另有 12,000 条临床光谱；50 位患者外部验证 | 30 类菌株准确率 82.2%；治疗分组 97.0%；MRSA/MSSA 89.1%；50 患者上 10 条光谱即可达 99.7% 治疗识别准确率 | 说明“弱信号光谱 + 深度学习”具有临床潜力 | 病种与患者规模仍有限；更大规模外部验证仍需要 | 这篇适合放在“深度学习 + 医学仪器信号”类讨论里 | 高 | 40 分钟 | citeturn12view0 |
| 3D Gaussian Splatting for Real-Time Radiance Field Rendering | Kerbl, B., Kopanas, G., Leimkühler, T., & Drettakis, G. (2023). *3D Gaussian Splatting for Real-Time Radiance Field Rendering*. *ACM TOG*, 42(4). | arXiv:2308.04079 | 在 1080p 下兼顾高质量与实时 NVS | 3D Gaussian 显式表示 + 交替优化/密度控制 + 各向异性协方差 + visibility-aware 渲染 | Mip-NeRF360、Tanks and Temples、Deep Blending、Blender | 达到 SOTA 质量与实时渲染；相较 Mip-NeRF360 训练时间从约 48 小时降到 35–45 分钟量级 | 奠定 3DGS 作为显式场景表示的基础 | 依赖静态、已标定位姿场景；在线和动态场景需额外设计 | 3DGS 不是“更快的 NeRF”，而是后续大量工作的新出发点 | 高 | 45 分钟 | citeturn11view0turn15view0turn15view2 |
| SplaTAM: Splat, Track & Map 3D Gaussians for Dense RGB-D SLAM | Keetha, N., Karhade, J., Jatavallabhula, K. M., Yang, G., Scherer, S., Ramanan, D., & Luiten, J. (2024). *SplaTAM*. CVPR 2024. | arXiv:2312.02126 | 把 3DGS 引入在线 RGB-D SLAM | 高斯表示下的在线 tracking + mapping；用 silhouette mask 表征密度 | ScanNet++、Replica、TUM-RGBD、ScanNet；评测 ATE 与渲染指标 | 在多个数据集上优于密集 SOTA；摘要概括为最高可达 2 倍提升 | 首批证明 3DGS 可作为 SLAM 地图表示的工作之一 | 依赖 RGB-D；在低质传感器数据上特征法仍可能更稳 | 说明“3DGS 不只是渲染表示，也能做在线建图” | 高 | 40 分钟 | citeturn9view0turn20view0turn20view3 |
| MM3DGS SLAM: Multi-modal 3D Gaussian Splatting for SLAM Using Vision, Depth, and Inertial Measurements | Sun, L. C., Bhatt, N. P., Liu, J. C., Fan, Z., Wang, Z., Humphreys, T. E., & Topcu, U. (2024). *MM3DGS SLAM…*. IROS 2024. | arXiv:2404.00923 | 将视觉、深度与 IMU 共同纳入 3DGS 地图，实现更稳的多模态 SLAM | 关键帧式 tracking/mapping；损失中融合 IMU 预积分、深度与光度渲染质量 | 发布 UT-MM 数据集，并在多个场景上与 3DGS SLAM SOTA 对比 | 跟踪提升约 3 倍、渲染质量提升约 5%，且可实时高分辨率渲染；项目页标注为 IROS 2024 Oral Pitch Highlight | 首次把 IMU 系统性接入 3DGS SLAM，并贡献多模态基准 | 主要在自建数据上验证；多传感器标定与同步要求高 | 是 3DGS-SLAM 从纯视觉走向多模态的重要一步 | 中 | 35 分钟 | citeturn9view1turn21search3turn21search12turn21search9 |
| ORB-SLAM: a Versatile and Accurate Monocular SLAM System | Mur-Artal, R., Montiel, J. M. M., & Tardós, J. D. (2015). *ORB-SLAM*. *IEEE Transactions on Robotics*. | DOI 10.1109/TRO.2015.2463671 | 在室内外多种场景中实现鲁棒实时单目 SLAM | 统一使用 ORB 特征做 tracking、mapping、relocalization、loop closing；自动初始化；关键帧生存竞争策略 | 在 27 个公开序列上全面评测 | 当时取得前所未有的性能和鲁棒性，并公开代码 | 经典特征式单目 SLAM 的里程碑系统 | 单目尺度歧义；依赖纹理特征，对动态/低纹理场景受限 | 任何 SLAM 课程或报告几乎都应该把它作为传统强基线 | 高 | 40 分钟 | citeturn10view0 |
| FAST-LIVO: Fast and Tightly-coupled Sparse-Direct LiDAR-Inertial-Visual Odometry | Zheng, C., Zhu, Q., Xu, W., Liu, X., Guo, Q., & Zhang, F. (2022). *FAST-LIVO*. IROS 2022. | arXiv:2203.00893 | 在多传感器融合里程计中兼顾精度、鲁棒性与速度 | 紧耦合 LIO + VIO 双直接法；LIO 直接配准原始点；VIO 最小化光度误差并做新离群点剔除 | 公开数据 + 自采设备数据；支持旋转式和固态 LiDAR，并能在 Intel/ARM 平台实时运行 | 相较同类系统性能更优、计算成本更低；IROS 2022 收录 | 体现了 LiDAR-视觉-IMU 紧耦合直接法的工程路线 | 依赖多硬件与精确标定；摘要公开数值有限 | 是“快而稳”的多传感器直接法里程计代表系统 | 中 | 45 分钟 | citeturn10view1turn25search1turn25search0 |

## 方法频次与年份分布

下面两张简单图基于上表中 22 篇论文的**主方法标签**与**首次公开年份**整理，目的是帮助你写综述时快速抓住“这份清单主要在研究什么、热点集中在哪几年”。这些统计不是论文原文直接给出的，而是基于上表逐篇归类后的综合结果；归类标准已在表中体现在“方法”和“一句话总结”两列中。citeturn0view0turn5view0turn1view0turn6view1turn7view1turn22view0turn23view0turn11view0turn10view0

```mermaid
xychart-beta
    title "主方法类别频次"
    x-axis ["高斯泼溅","任务向量/模型编辑","Transformer式3D重建","自监督学习","残差连接变体","经典/多传感器SLAM","Cost Volume MVS","Neural SDF","光谱+深度学习"]
    y-axis "篇数" 0 --> 6
    bar [5,5,3,2,2,2,1,1,1]
```

```mermaid
xychart-beta
    title "首次公开年份分布"
    x-axis [2015, 2018, 2019, 2021, 2022, 2023, 2024, 2025, 2026]
    y-axis "篇数" 0 --> 7
    bar [1,1,1,2,2,4,6,4,1]
```

## CSV 下载与时间预算

按我为“阅读 + 核心信息提取 + 表格整理”给出的估算，这 22 篇论文的总工作量约为 **900 分钟，即 15 小时**。如果你只是为了完成课程作业而不是逐篇精读全文，可以把它拆成两层：先用 **4–5 小时**完成本表中的“摘要级整理”，再挑选 1–3 篇主论文做更深入的方法推导与实验分析，这样会更符合一般课程 report 的时间回报比。

CSV 文件已生成，可直接下载：

[下载 CSV 汇总表](sandbox:/mnt/data/论文清单综合研读汇总_中文列.csv)

## 开放问题与说明

这份整理已经能直接支撑你写“综述型比较表”和“选题方向判断”，但有三点需要你在正式作业中自己把握。第一，少数最新论文是 **preprint / tech report / conference page + arXiv** 的组合来源，因此我对实验细节采用了保守表述；这类条目我已经标成“中”置信度。第二，Markdown 表中的“完整引文”为了可读性采用了压缩后的 APA 风格；极长作者列表按 APA 省略号方式写出。第三，表中“局限/弱点”一列一部分来自论文自述，一部分来自对方法设定与实验边界的归纳性判断，适合作为你后续“critical thinking”部分的起点，而不应逐字照抄为作者原话。