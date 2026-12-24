# MA-DB-NSC-Guarded-SDF v7.1

在 v7 区域主分支、方向性边界辅助分支和冲突域 SDF 仲裁上增加 CT/MRI 输入适配。科研原型，非临床认证软件。原始 v7 对照源码在 `legacy_v7/`。新版入口是 `refine.py`，不要调用旧版 `legacy_v7/predict.py` 来处理非零截距或 MRI。

## 1. 数据要求

- 同一病例、同一空间网格、同一目标的标量 3D NIfTI 图像与三份初始分割。ge1 是外层，ge2 是待精修的初始分割，ge3 是内层；严格要求 ge3 ⊆ ge2 ⊆ ge1。不是按体积排序的近似嵌套。非嵌套直接报错，不自动修补。
- 三份预测应为二值 0/1，或通过 `--labels` 指定原始多类别标签。概率图、4D MRI、DICOM 文件不能直接输入。4D/MRI 多序列先明确选取一个已配准的序列。DICOM 先用合规转换器转换为 NIfTI，确保 modality LUT/RescaleSlope/Intercept 正确应用；不得重复缩放。
- 图像与 mask 的 shape、有效仿射矩阵须相同（容差 0.01 mm）。空间单位转成 mm；无单位需要用户确认后 `--assume-mm`。无有效 qform/sform、二者明显冲突、剪切网格等拒绝。不可通过篡改头信息伪造对齐。若需要配准/重采样，在外部完成并核对，标签用最近邻。
- 原始文件保持不变。NIfTI-1 原生后端支持常见整数及浮点数据，读取有效 slope/intercept；零或未定义 slope 按无缩放处理。推荐有条件安装 nibabel，`--backend nibabel` 或 auto。当前实测仅原生后端，nibabel 未安装，未实测。输出是 NIfTI-1 uint16 二值标签，毫米单位、同一有效仿射（以 sform 写出），不是逐字节保留所有原始头字段。

## 2. 安装

实际测试 Python 3.13.5 环境，依赖见 requirements.txt。建议独立环境 Python 3.11–3.13，选择能安装相应依赖的版本。CPU 推理，不依赖 GPU。

```bash
pip install -r requirements.txt
# 可选（N4、扩展 NIfTI 支持；本次环境未运行这两个可选后端）
pip install -r requirements-optional.txt
python validation/test_adaptation.py
```

## 3. 六套配置

| 配置 | 用途 | 灰度尺度 | 局部物理半径 | 单次残差/累计场上限 |
|---|---|---|---|---|
| amos_0013_legacy.json | 已知 AMOS0013 回归 | HU [-200,300]、固定 sigma 30 | 30 mm | 4/12 mm |
| amos_ct.json | 新 AMOS CT | HU [-200,300]、固定 sigma 30 | 30 mm | 4/12 mm |
| lits_liver_ct.json | 整肝 CT | HU [-200,300]、自适应方向 sigma | 40 mm | 4/12 mm |
| amos_mri.json | AMOS MRI | ROI 鲁棒归一化、自适应 sigma | 30 mm | 4/12 mm |
| liver_mri.json | 单序列肝 MRI | 同上 | 40 mm | 4/12 mm |
| mmwhs_mri.json | MM-WHS 心脏子结构 MRI | 同上 | 20 mm | 3/8 mm |

仅 legacy 配置在原真实病例复现 v7 最佳结果（已知病例事后参数）。其他是探索性起始配置，不是数据集最优参数。所有新通用配置采用先验权重 [0.25,0.5,0.25]，避免把已知病例偏向 ge3 的选择硬编码到其他病例。MM-WYS 暂按 MM-WHS 理解；如果是另一数据集，使用正确标签和 MRI 配置。实际 spacing 驱动 auto：max/min < 1.5 选择 3D，否则 2.5D，厚层轴自动置于内部工作轴2；原网格输出，不重采样。MM-WHS 官方 b-SSFP MRI 原始采集约 2 mm，重建约 1 mm；重建不意味着恢复真实分辨率。

## 4. 使用

```bash
# LiTS 三份多类预测（1 肝、2 肿瘤；整肝合并）
python refine.py --image volume-0.nii.gz --ge1 ge1.nii.gz --ge2 ge2.nii.gz --ge3 ge3.nii.gz --labels 1 2 --config configs/lits_liver_ct.json --out results/lits_000
# MM-WHS 心肌（原始编码 205；二值输入省略 --labels）
python refine.py --image mr_image.nii.gz --ge1 ge1.nii.gz --ge2 ge2.nii.gz --ge3 ge3.nii.gz --labels 205 --config configs/mmwhs_mri.json --out results/mr_001_myo
# 肝 MRI，三份二值初始分割
python refine.py --image liver_mr.nii.gz --ge1 ge1.nii.gz --ge2 ge2.nii.gz --ge3 ge3.nii.gz --config configs/liver_mri.json --out results/liver_mr_001
# AMOS 多类别初始分割，肝原始标签通常 6；核对本地 dataset.json
python refine.py --image amos_xxxx.nii.gz --ge1 ge1.nii.gz --ge2 ge2.nii.gz --ge3 ge3.nii.gz --labels 6 --config configs/amos_ct.json --out results/amos_liver
# 可选字段、参数覆盖（JSON 值），开启 N4 需安装 SimpleITK
python refine.py --image image.nii.gz --ge1 ge1.nii.gz --ge2 ge2.nii.gz --ge3 ge3.nii.gz --config configs/liver_mri.json --set save_fields=true --set local_radius_mm=35 --out results/custom
```

AMOS 原始标签 1 脾、6 肝（核对版本）；MM-WHS 原始编码 205 心肌、420 左房、500 左室、550 右房、600 右室、820 升主动脉、850 肺动脉。MM-WHS 若重编码过，必须使用本地真实编码。整肝任务不是独立肿瘤分割。MRI T1/T2/DWI/ADC、多增强时相分别建模；定量 ADC 不应默认使用普通 MRI 强度预处理。N4 只作为可选试验，尚未运行验证，正信号组织阈值为启发式。

`batch.py` 使用 `examples/batch_manifest.csv` 的格式逐病例逐器官运行，标签列分号分隔，二值输入留空。替换示例路径后从工程根目录执行 `python batch.py --manifest my_cases.csv --out batch_results`。已有 freeze 的结果不会覆盖。失败见单病例日志；清理失败的输出目录或改新目录后重跑。单器官输出均为 0/1；多器官独立结果存在交叠风险。`merge_labels.py --ge2 original_multilabel.nii.gz --organ 205=result_myo/refined.nii.gz --organ 500=result_lv/refined.nii.gz --out merged.nii.gz` 仅在不与其他器官/未修改类别冲突时合并；有冲突拒绝，不是联合多器官优化。合并后重新评估。不要用合并脚本覆盖 LiTS 原始肿瘤标签；整肝结果单独保存二值。

## 5. 算法与保护

1. 仅依据 ge1 的 bbox 外扩 roi_mm 裁剪，构建三份近似 SDF、内外壳层及共同表面。
2. CT 应用有效缩放后裁剪物理强度；MRI 在 ge1 物理扩张 ROI 内以非零信号统计百分位、median/IQR（或 z-score）。非零过滤只用于归一化统计，并不代表完整组织/空气分割。MRI 背景、低对比及伪影仍可能影响训练；需要查看诊断。
3. 自适应方向灰度差尺度为各轴 shell/anchor 近邻绝对相邻灰度差百分位（默认75），设置下限；同一 sigma 用于主、辅、仲裁及代理 energy。CT 固定模式仍是 30 HU。区域 15 特征仅收集训练/查询点；MRI 相对剖面在原32维之外增加18维（两尺度），不要求固定亮暗方向。
4. 训练轴向局部、物理空间局部及内外壳层加权模型，5轮 SDF/图割交替及嵌套投影。3D 模式增加第三轴平滑、梯度、面特征；近边界距离采用 3D EDT。2.5D 用面内特征/距离和三维局部模型。近边界采样基于体素中心 EDT，不是精确表面距离。
5. 边界训练不足/伪标签留出评分不足时保留 A；区域样本不足/伪标签 CV 不足时保留 ge2。所有候选严格满足嵌套约束并校验共同表面保持。输入异常/内存不足报错，不假装成功。
6. 辅助 B 使用独立方向边界代价及区域证据，冲突域求图割，接受的修正转为受控 SDF 残差，最后投影到嵌套可行域。通用 `selection=proxy` 仅在代理能量+编辑惩罚不增加、修改比例不超过阈值时接受，否则回退 A。`dual_fixed` 日志表示本次双分支被采用，包括通过 proxy 检查的情形；查看完整 config 与 arbitration。代理不是已校准真实风险，不保证 Dice 或 HD95 改善。

## 6. 重要可调参数

全部参数 JSON 配置集中于 `config.py`；命令行 `--set key=JSON` 可覆盖。优先根据物理尺度、器官大小与验证集调整，不用测试真值进行挑选。

| 参数 | 含义 |
|---|---|
| modality, normalization, percentiles | CT/MRI；none/robust/zscore；MRI截断分位 |
| ct_clip | CT截断，默认 [-200,300] HU；保留原值单位前提 |
| n4 | 可选 N4，默认 false |
| spatial_mode, plane_axis | legacy/auto/2.5d/3d；内部厚层轴0/1/2（非legacy） |
| graph_sigma_mode, graph_sigma, graph_sigma_quantile, graph_sigma_floor | fixed/adaptive；固定值/自适应分位/下限 |
| roi_mm, train_band_mm, near_mm | ROI扩展、远端样本窄带、近边界样本范围 |
| optimization_band_mm | 近边界采样窄带；图割实际编辑域是完整不一致壳层，最终另由残差上限限制 |
| axial_step_mm, axial_train_mm, axial_sigma_mm, axial_support_mm | 局部模型中心、训练范围、融合尺度、传播范围；legacy 使用旧固定切片数 |
| local_radius_mm, local_centers, shell_sigma_mm | 物理空间局部模型半径、中心数、壳层训练权重尺度 |
| prior_weights | 3个初始SDF权重，非负和为1；legacy [0,.5,.5] |
| main_rounds, main_image_weight, aux_image_weight | 主分支轮数及两分支区域证据强度 |
| aux_appearance | physical30/blend/shellblend（physical30 是历史键名，实际半径由 local_radius_mm 控制） |
| anchor_sigma_mm, residual_clip_mm, cumulative_cap_mm | 锚点保护距离、单步残差、相对初始场累计残差（不是精确几何位移） |
| edge_strength, arbitration_penalty, graph_smoothness | 有向边界强度、主分支保护、Potts 平滑 |
| min_region_cv, min_boundary_cv, min_boundary_positive | 共识伪标签留出评分及样本下限；非真实准确率 |
| selection, proxy_edit_penalty, max_edit_fraction | fixed/proxy；代理回退参数 |
| max_crop_voxels, max_graph_voxels, max_training_per_class | 默认 1600万 crop 体素、150万不一致节点、每类6万记录；非实际内存保证 |
| threads, sample_seed, save_fields | CPU线程、随机种子、是否保存裁剪隐式场 |

大型 LiTS 的薄层体积可能超过默认预算。先检查 `diagnostics`/日志中 crop 与 shell 大小。可在有充足 RAM 的机器明确提高上限；不要为绕过限制随意减少上下文、降采样或切断器官。实现仍有整 crop EDT/边缘数组及图割内存开销，没有完成超大规模分块图割；未实测真实大体积 LiTS。建议初次每次仅运行一个病例。

## 7. 输出与评价

`ge2.nii.gz`, `main_A.nii.gz`, `aux_B.nii.gz`, `refined.nii.gz`, `anchors.nii.gz`, `diagnostics.json`, `freeze.json`。可选 `fields_crop.npz` 含裁剪 field、initial_field、crop_lo/hi、spacing、affine，隐式场未强制 Eikonal 重初始化。

独立评价必须指定真值标签（如果真值是多类），例如：

```bash
python evaluate.py --predictions results/lits_000 --gt segmentation-0.nii.gz --gt-labels 1 2 --csv results/lits_000_eval.csv
python evaluate.py --predictions results/mr_001_myo --gt mr_gt.nii.gz --gt-labels 205 --csv results/mr_001_myo_eval.csv
```

推理不接收 GT 参数。评价先核验 freeze 中记录的源码、输入及输出 hash，再读取 GT。旧实验 freeze 记录原运行机器绝对路径，解压到本地后不能直接用它重新校验输入；重新推理生成本机 freeze，历史 CSV/日志保留原始记录。源码哈希仅覆盖当时列出的顶层 Python 源文件，不是完整依赖锁或安全隔离证明。`CHECKSUMS.sha256` 额外覆盖本包所有文件。指标定义与 v7 一致：物理体素中心表面点、合并双向距离的 HD95/ASSD、另列双向 P95 最大值、2 mm 表面 Dice；非表面积加权。MM-WHS 官方血管评价可能有长度裁剪协议，不能把这里的通用评价等同挑战官方成绩。

## 8. 实验实测（冻结后评价）

| 组别 | 初始 Dice | A Dice | 最终 Dice | 初始→最终 HD95(mm) | 初始→最终 ASSD(mm) | 初始→最终 SD2 |
|---|---:|---:|---:|---|---|---|
| AMOS0013 legacy（真实CT） | .899525 | .923183 | .924936 | 9.108→5.948 | 1.743→1.135 | .7700→.8290 |
| AMOS0013 general CT（同病例） | .899525 | .920508 | .922085 | 9.108→6.297 | 1.743→1.191 | .7700→.8219 |
| 同病例 .5/-1024 编码 | .899525 | .923183 | .924936 | 9.108→5.948 | 1.743→1.135 | .7700→.8290 |
| 同病例 2/-1024 编码 | .899525 | .923183 | .924936 | 9.108→5.948 | 1.743→1.135 | .7700→.8290 |
| CT 强度变换压力测试，非 MRI | .899525 | .918633 | .920317 | 9.108→6.380 | 1.743→1.207 | .7700→.8213 |
| 3D 合成椭球（MM-WHS配置） | .895513 | .987551 | .987577 | 2.729→1.100 | 1.396→.178 | .5532→1.0 |
| 肝形状 CT 合成（LiTS配置） | .883067 | .991477 | .991798 | 4.985→1.100 | 2.597→.185 | .3530→1.0 |
| 肝形状 MRI 风格合成 | .883067 | .982923 | .982637 | 4.985→1.100 | 2.597→.387 | .3530→1.0 |

真实 CT 仅1位患者，重复编码不是新患者。MRI 风格 CT 仅人工强度反转/增益，不具备真实 MRI 结构对比；肝形状和椭球是人工容易区分的边界。最后一组双分支略低于 A，AMOS 通用 CT 低于已知最优 legacy；如实保留。不能据此报告任何真实 MM-WHS、LiTS 或肝 MRI 性能。11 项工程测试通过；N4 和 nibabel 可选路径未运行；真实大体积肝脏、正式多器官联合优化尚未测试。真实泛化需要用户提供每例图像、三份初始嵌套分割及仅用于评估的 GT，按患者独立划分验证/测试。

复现：

```bash
python validation/reproduce.py --out new_validation
# 可选 AMOS0013 真数据：目录中仅 ct.nii.gz, ge1.nii.gz, ge2.nii.gz, ge3.nii.gz
python validation/reproduce.py --out new_validation_with_amos --amos-input-dir /data/amos_prediction_only --amos-reference /data/amos_label.nii.gz
```

合成参考只是生成 fixture；所有推理 subprocess 先结束并冻结，再执行评价。脚本已通过编译检查；实际8组结果来自等价的逐条命令，统一复现入口未全部重跑。历史 log、原冻结记录、指标与审计见 `validation/`。包内不重复包含完整原始 CT、编码后的大图、原患者真值；`validation/fixtures/` 包含小型合成数据，肝形状 fixture 由脚本生成。

## 9. 参考数据集说明

- MM-WHS 官方数据说明：https://zmiclab.github.io/zxh/0/mmwhs/data.html
- LiTS benchmark: https://pmc.ncbi.nlm.nih.gov/articles/PMC10631490/
- AMOS22: https://amos22.grand-challenge.org/ ; https://arxiv.org/abs/2206.08023
- 数据集标签与参数均应按实际本地版本核对。算法工程适配不等于跨数据集性能保证。
