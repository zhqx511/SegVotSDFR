# new_mbz3 与 Stage II v7.1 复现包（不含模型权重，不含 with-TTA / pure-direct no-TTA 输出树）

整理时间：2026-12-11（Asia/Shanghai）
包路径：`/data/zhengquanxin/t303u_repro_new_mbz3_stage2_v71_noweights_20261211/`

本包按 2026-12-11 23:39 的要求另建。此前含权重和两套 Stage I 大输出的包仍在
`/data/zhengquanxin/t302u_repro_new_mbz3_stage2_v71_20261211/`，未删除。

## 本包不包含

- 模型权重（40 个 `checkpoint_final.pth`，约 8.3 GiB）。
- new_mbz3 with-TTA 输出树（t227u，约 271G，主体是各臂裁剪体和逐臂预测）。
- pure-direct no-TTA 输出树（t283u，约 271G）。

因此，**不能**从原始影像重新跑 Stage I 四模型推理。Stage I 的方案和代码仍保留，便于阅读流程；真正重跑 Stage I 需要权重，而权重按要求不在包内。

保留的 Stage I 结果是逐例指标，不是分割掩膜：

- `outputs/stage1_case_metrics/results.csv`
- `outputs/stage1_case_metrics/per_case_dice_hd95_assd.csv`
- `outputs/stage1_case_metrics/means.json`
- `outputs/stage1_case_metrics/manifest.jsonl`
- `outputs/stage1_case_metrics/score_json/`（882 个 `score.json`）
- `outputs/stage1_14combo_ge1ge2/`（14 个模型组合的 ge1/ge2 逐例 Dice）

## Stage II 如何在没有 with-TTA 输出树的情况下复现

原始 v7.1 驱动 `code/stage2/run_882_batch.py` 从 with-TTA 病例目录读取 `*_ge14.npz` 和 `score.json`，再导出对齐后的 `prepared/ge1.nii.gz`、`ge2.nii.gz`、`ge3.nii.gz`。这些 npz 属于被排除的 with-TTA 输出，本包没有放入。

驱动已经把对齐后的 ge1/ge2/ge3 写在每个病例的 `prepared/` 里，本包保留了这些文件。`scripts/rerun_stage2_from_prepared.py` 用这些 prepared 掩膜和原始影像调用同一套 `refine.py` 与 `evaluate.py`，输出只写到 `repro_runs/`，不会改归档结果。归档输出是硬链接，指向原始运行文件。

已核对的重跑（掩膜逐体素一致）：

- `amos_ct_0001_liver`（AMOS CT）
- `amos_mri_0507_liver`（AMOS MRI）
- `amos_mri_0518_liver`（方形视野，原导出强制 `transpose(2,1,0)`；prepared 已对齐，重跑不再转置）
- `ct_lits_0`（LiTS）
- `ct_lits_5081`（MM-WHS，original `mr_train_1001`，器官 LV）

全量 882 例重跑写在 `repro_runs/shards/`。是否全部一致，以该目录下各分片的 `rerun_compare.json` 为准。

原始影像不在包内。默认根目录：

`REPRO_RAW_ROOT=/data/zhengquanxin/work/backup/lunwen/data`

其下为 `AMOS22`、`LiTS/Task03_Liver`、`MM-WHS`。

## 目录

```
docs/                         本说明、方案与结论
code/stage1/                  new_mbz3 with-TTA 推理与评分代码（运行仍需权重，权重未放入）
code/stage2/                  v7.1 refine / evaluate / 原 882 驱动
code/ablation/                t284u 消融代码
code/model3/                  t295u 三模型组合 v7.1 代码
code/intersect_union/         t290u 交并评分代码
code/combo14/                 t233u 14 组合评分代码
code/env_snapshot/            DA5 trainer 快照
inputs/lists/                 官方 882 列表、MM-WHS 病例映射
inputs/packs/                 new_mbz3 pack.json
inputs/totalseg_cache/        Stage I 使用的 TotalSeg 缓存（推理读缓存，不调用 TotalSeg）
outputs/stage1_case_metrics/  Stage I 逐例指标
outputs/stage1_14combo_ge1ge2/
outputs/stage2_v71_new_mbz3_vote2/   v7.1 主结果，含 prepared 输入掩膜和 refined 等输出掩膜
outputs/stage2_v71_ablation/
outputs/stage2_v71_3model/
outputs/stage2_v71_intersect_union/
outputs/derived_sdf0_v71/     由保存的掩膜事后导出的 SDF0 表面，不是原始运行产物
scripts/rerun_stage2_from_prepared.py
scripts/derive_sdf0.py        可导出完整 SDF 体；完整体约每例十余 MB，未对 882 例全部生成
scripts/derive_sdf0_surface.py
repro_runs/                   复现检查的新输出
```

## 方案

### new_mbz3（Stage I）

- 包定义：`inputs/packs/pack.json`
- scheme：`sax2d_GT_dilate4_pad16__other_arms_unchanged_from_new_mbz2`
- 推理窗：一个 TotalSeg dilate4+pad16 窗，SAX2D、SAX3D、LAX2D、LAX3D 共用。
- LAX：同一裁剪后转到 cor `(1,0,2)` / sag `(2,1,0)`，再做成 480 立方、header 1 mm。
- TotalSeg 缺失或为空时跳过，不用 GT ROI 回退。
- with-TTA 流程含镜像 TTA 和 volume-gate。本包不附带该流程的输出树。
- 病例列表：`inputs/lists/per_case_nonbladder_882.csv`，md5 `16da48dde1c18a89f19c214ddda94ce2`。
- new_mbz3 是实验包，不替代论文锁定的官方包 new_mbz2。官方 new_mbz2 的 ge2 均值是 0.920852。
- 目标域 GT 只用于评估。SAX2D 训练使用了供体 GT 的 dilate4+pad16 ROI。

四臂：A=SAX2D，B=SAX3D，C=LAX2D，D=LAX3D。
ge1=VoteUnion（至少 1 票），ge2=Vote2（至少 2 票），ge3、ge4 同理。

### Stage II v7.1

- 方法：MA-DB-NSC-Guarded-SDF v7.1。
- 输入：`--ge1` = new_mbz3 VoteUnion，`--ge2` = new_mbz3 Vote2，`--ge3` = ge3。嵌套关系 M3 ⊆ M2 ⊆ M1。
- 方形视野修复：当 `shape[0]==shape[2]` 时强制 `transpose(2,1,0)`，避免恒等分支跳过转置。
- LiTS 评分标签只用 `[1]`（肝实质），与 new_mbz3 Vote2 一致。LiTS `max_crop_voxels=80e6`，`max_graph_voxels=3e6`。
- 失败回退：保留该例 Vote2，Δ=0，计为平局，仍计入 882 均值。主结果失败例是 `amos_ct_0156_rkidney`。
- `save_fields=false`，原始运行没有保存 SDF 体。

## 从 raw 到各阶段输入

1. 原始影像位于上述 raw 根目录。
2. Stage I 不重新跑 TotalSeg，而是读取 `inputs/totalseg_cache/{lits_abd,amos_abd,mmwhs_heart}`。
3. 由 TotalSeg 掩膜膨胀 4、外扩 16，得到四臂共用窗。
4. 四模型在该窗内做 with-TTA 推理，得到各臂掩膜，再投票得到 ge1–ge4。这些掩膜和裁剪体在被排除的 with-TTA 输出树中。
5. Stage II 读取对齐后的 ge1、ge2、ge3。本包中这些输入位于 `outputs/stage2_v71_new_mbz3_vote2/runs_882/<case>/prepared/`。
6. v7.1 输出 refined、main_A、aux_B、anchors，以及逐例 metrics。

## 结果与结论

Stage I new_mbz3 with-TTA，n=882：

| 输出 | Dice | HD95 mm | ASSD mm |
|---|---:|---:|---:|
| SAX2D | 0.874174 | 10.268062 | 3.219487 |
| SAX3D | 0.887087 | 8.486726 | 2.041101 |
| LAX2D | 0.864386 | 9.243445 | 2.194560 |
| LAX3D | 0.909414 | 7.992427 | 1.729355 |
| ge1 | 0.915059 | 8.126424 | 1.761415 |
| ge2 | 0.921107 | 6.301299 | 1.418896 |
| ge3 | 0.887186 | 7.788680 | 1.930759 |
| ge4 | 0.803159 | 13.791147 | 3.886014 |

Stage II v7.1，输入为 new_mbz3 Vote2，n=882，成功精修 881，失败回退 1：

- Vote2 Dice 0.921107，95% CI 0.914632–0.927582
- refined Dice 0.930524，95% CI 0.924682–0.936366
- ΔDice +0.009417，95% CI 0.007413–0.011421
- Vote2 HD95 6.301299，refined HD95 5.838384，ΔHD95 −0.462914
- Vote2 ASSD 1.418896，refined ASSD 1.293209，ΔASSD −0.125688
- 相对该次输入 Vote2 的胜/平/负：723/2/157
- 平局例：`amos_ct_0156_rkidney`、`amos_ct_0212_rkidney`
- 成功例上，导出的 Vote2 Dice 与 new_mbz3 记录的 Vote2 Dice 最大绝对差为 0

这里的胜负比较对象是 new_mbz3 Vote2，不是官方 new_mbz2 VoteUnion(ge1)。

消融（t284u）Dice 均值：A0 0.921107，A1 0.929902，A2 0.927756，A3 0.930391，A4 0.930291，A5 0.929558，A5b 0.927548，A6 0.930524。A6 即完整 v7.1。该消融表里的 ASSD 与主结果表的 ASSD 定义不完全相同：消融 A0 ASSD 为 1.367714，主结果 Vote2 ASSD 为 1.418896。比较时不要混用。

交并（t290u）：在 881 个成功例上 A6 ⊆ ge1，因此 A6 ∩ ge1 等于 A6，Dice 仍为 0.930524。A6 ∪ ge1 的 882 均值为 0.914711。失败例按 Vote2 回退计入。

三模型留一组合经 v7.1 后的 Dice：BCD 0.923434（失败回退 2），ACD 0.918492（18），ABD 0.911787（20），ABC 0.903971（21）。表中的胜/平/负是相对各组合自己的 Stage I Vote2。

结论：在 new_mbz3 with-TTA 的 Vote2 上，v7.1 把 882 例平均 Dice 从 0.921107 提高到 0.930524，HD95 和 ASSD 同时下降。这个比较使用的是 new_mbz3，不是官方 new_mbz2。

## SDF0

原始 v7.1 配置 `save_fields=false`，没有保存 SDF 或最终隐式场。`outputs/derived_sdf0_v71/<case>/refined_sdf0_surface.nii.gz` 和 `vote2_sdf0_surface.nii.gz` 是事后从已保存掩膜导出的离散零等值面：掩膜内部、在 6 连通下接触背景的体素。它们不是原始运行保存的场。完整 SDF 体可用 `scripts/derive_sdf0.py` 按同样的 `sdf()` 再生成。

## 复现命令

```bash
cd /data/zhengquanxin/t303u_repro_new_mbz3_stage2_v71_noweights_20261211
export REPRO_RAW_ROOT=/data/zhengquanxin/work/backup/lunwen/data
/root/miniconda3/envs/ubench/bin/python scripts/rerun_stage2_from_prepared.py --case amos_ct_0001_liver
```

环境记录：nnunetv2 2.7.0，torch 2.12.0，numpy 2.2.6，scipy 1.13.1，SimpleITK 2.5.2，MedPy 0.5.2，nibabel 5.4.2，pandas 2.3.1。Stage II 本身不加载 nnU-Net 权重。
