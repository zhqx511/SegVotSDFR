# SegVotSDFR

论文方法 **SegVotSDFR** 的标准代码工程，包含两部分：

- **Stage I**（论文 Sec. 3.3）：SAX2D / SAX3D / LAX2D / LAX3D 四个模型，加受限 InstanceNorm TTA，再做嵌套投票，得到 VoteUnion / Vote2 / Vote3+ / Vote4，代码中分别记为 ge1 / ge2 / ge3 / ge4。
- **Stage II**（论文 Sec. 3.4）：以 Vote2（ge2）为粗分割，在完全嵌套的 ge3 ⊆ ge2 ⊆ ge1 约束下做受防护的双分支 SDF 精修。主分支 Main A 做连续与离散 SDF 交替，辅助分支 Auxiliary B 学习方向性边界，然后在冲突域做仲裁，输出 guarded 结果 refined。

本工程由上游复现包 `t307u_repro_new_mbz3_stage2_v71_noabl_no3model_20261213` 整理而来。**算法计算逻辑和默认超参数都没有改动**，只整理了目录、文件名、注释、路径参数和运行脚本。原文件与新文件的对应关系、改动明细见 [整理说明.md](整理说明.md)。

> 论文中声明的代码地址：https://github.com/zhqx511/SegVotSDFR 。本整理结果只保存在本地，没有推送到 GitHub。

## 目录结构

```
SegVotSDFR/
  README.md                     本文件
  整理说明.md                   整理记录：文件映射、改名、路径参数化、保留的历史路径
  requirements.txt
  .gitignore
  code/
    stage1/                     Stage I
      case_worker.py            单例（腹部）/ 单个体数据（MM-WHS）推理 + 投票   （原 t227u_case_worker.py）
      fleet.py                  多 GPU 调度，按 queue.json 逐个启动 case_worker   （原 t227u_fleet.py）
      metrics_hdassd.py         Stage I 的 Dice / HD95 / ASSD 评分                 （原 t227u_hdassd.py）
      tta.py                    受限 TTA 辅助函数                                  （原 tta_lib.py）
      queue.json                848 个作业（831 个腹部病例 + 17 个 MM-WHS 体数据），对应 882 个病例评分
      PROTOCOL.md               上游 Stage I 运行协议（历史记录）
    stage2/                     Stage II（保持上游的扁平 import 方式）
      refine.py                 单例精修入口：Main A / Auxiliary B / 仲裁 / 保留 Main A
      dual.py                   方向性边界证据与图割仲裁
      guarded_sdf/              受防护 SDF 核心（core.py）与超参数（config.py）
      preprocessing.py, image_io.py, legacy_support.py, config.py, merge_labels.py
      run_882_batch.py          882 例批量：导出 ge1/ge2/ge3，然后逐例 refine + evaluate
      batch.py                  按 manifest CSV 逐例调用 refine.py
      evaluate.py               离线评估：先核验 freeze.json，再读取 GT
      configs/                  各数据集/模态的配置 JSON（代码实际读取的唯一一份）
      examples/batch_manifest.csv
      validation/               合成数据工程验证（reproduce.py、make_liver_phantom.py、test_adaptation.py、fixtures/）
      legacy_v7/                上游保留的 v7 旧版代码（只读参考）
      README.md, CHECKSUMS.sha256, requirements*.txt
  scripts/                      运行入口脚本
    run_stage1_case.sh          单例 Stage I
    run_stage1_fleet.sh         Stage I 批量调度 + 指标监视
    run_stage2_batch.sh         Stage II 882 例批量
    run_stage2_refine.sh        Stage II 单例精修
    run_stage2_evaluate.sh      Stage II 评估
    rerun_stage2_from_prepared.py   用已保存的 prepared/ge1,ge2,ge3 重跑 Stage II
    derive_sdf0.py, derive_sdf0_surface.py, compare_shard_reruns*.py   上游辅助脚本
  inputs/
    lists/per_case_nonbladder_882.csv   882 例清单（md5 16da48dd...）
    lists/MMWHS_CASE_ID_MAP.csv         MM-WHS 病例编号映射
    packs_parent/new_mbz3/pack.json     new_mbz3 模型包描述（记录各 slot/arm 的 checkpoint）
    totalseg_cache/                     TotalSeg 窗口缓存（需自行放入：amos_abd/、lits_abd/、mmwhs_heart/）
  weights/                      nnUNet 权重（需自行放入，见下文）
  data/                         原始影像默认根目录（或用 REPRO_RAW_ROOT 指向别处）
  outputs/                      运行产物
  docs/                         上游说明副本
  extras/                       非主流程：ablation（消融）、model3（三模型组合）、combo14（14 组合评分）、intersect_union（交并集评分）、env_snapshot（DA5 trainer）
```

## 环境

```bash
cd /path/to/SegVotSDFR
export SEGVOT_ROOT="$PWD"
export SEGVOT_PYTHON=python        # 或 conda 环境（上游常用 ubench）中的 python
pip install -r requirements.txt    # Stage II：numpy scipy scikit-learn threadpoolctl（另需 pandas）
```

- Stage II 只需要 CPU，依赖 numpy、scipy、scikit-learn、threadpoolctl；`run_882_batch.py` 另外用到 pandas。
- Stage I 需要 GPU、PyTorch、SimpleITK、nnUNetv2，以及 `extras/env_snapshot/` 中的 DA5 trainer（`nnUNetTrainerDA5_250epochs`）；`metrics_hdassd.py` 需要 medpy。

### 路径与环境变量

所有路径的优先级都是：**命令行选项 > 环境变量 > 工程内默认值**。

| 变量 | 作用 | 默认值 |
|---|---|---|
| `SEGVOT_ROOT` | 工程根目录 | 脚本所在目录的上一级 |
| `SEGVOT_PYTHON` | Python 解释器 | `python` |
| `REPRO_RAW_ROOT` 或 `SEGVOT_RAW_ROOT` | 原始影像根目录，下面应有 `AMOS22/`、`LiTS/Task03_Liver/`、`MM-WHS/` | `<repo>/data` |
| `SEGVOT_STAGE1_OUT` | Stage I 输出根目录（`case_worker`、`fleet`、`metrics_hdassd` 共用） | `<repo>/outputs/stage1_new_mbz3_with_tta` |
| `SEGVOT_STAGE1_EVAL` | Stage I HD95/ASSD 汇总输出目录 | `<repo>/outputs/stage1_eval` |
| `SEGVOT_WEIGHTS_ROOT` | nnUNet 权重根目录 | `<repo>/weights` |
| `SEGVOT_STAGE2_OUT` | Stage II 批量输出根目录（`--out`） | `<repo>/outputs/stage2_v71_new_mbz3_vote2` |
| `SEGVOT_STAGE1_CASES` | Stage I 病例目录，内含 `<case_id>/score.json` 和 `*_ge14.npz`（`--pack`） | `$SEGVOT_STAGE1_OUT/new_mbz3/cases` |
| `SEGVOT_STAGE1_RESULTS` | Stage I results.csv（`--results-csv`） | `$SEGVOT_STAGE1_OUT/new_mbz3/results.csv` |
| `SEGVOT_CASE_LIST` | 882 例清单（`--case-list`） | `<repo>/inputs/lists/per_case_nonbladder_882.csv` |
| `SEGVOT_STAGE2_ARCHIVE` | `rerun_stage2_from_prepared.py` 读取的归档 runs_882 目录（`--arch`） | `<repo>/outputs/stage2_v71_new_mbz3_vote2/runs_882` |
| `WORKERS` / `ONLY_CASES` | Stage II 批量的进程数 / 只跑部分 case_id（也可用 `--workers` / `--only-cases`） | 40 / 全部 |
| `SEGVOT_SKIP_INPUT_MD5=1` | 跳过 `run_882_batch.py` 对 results.csv 和清单的 md5 校验（也可用 `--skip-input-md5-check`） | 不跳过 |

## 完整执行流程

### 第 0 步：准备数据、列表、缓存和权重

1. **原始影像**：放到 `data/` 下，或用 `REPRO_RAW_ROOT` 指向所在目录：
   - `data/AMOS22/images{Tr,Va,Ts}/amos_XXXX.nii.gz`，`labels{Tr,Va,Ts}/amos_XXXX.nii.gz`
   - `data/LiTS/Task03_Liver/imagesTr/liver_N.nii.gz`，`labelsTr/liver_N.nii.gz`
   - `data/MM-WHS/mr_train_XXXX_image.nii.gz`，`mr_train_XXXX_label.nii.gz`
2. **列表与模型包**：`inputs/lists/` 和 `inputs/packs_parent/new_mbz3/pack.json` 已随工程提供。
3. **TotalSeg 缓存**：放入 `inputs/totalseg_cache/amos_abd/amos_XXXX/{liver,spleen,kidney_right}.nii.gz`、`inputs/totalseg_cache/lits_abd/lits_N/liver.nii.gz`、`inputs/totalseg_cache/mmwhs_heart/mr_train_XXXX_heart.nii.gz`。缺少或为空时，该病例记为 missing_totalseg / empty_window 并跳过，不会退回用 GT 做 ROI。
4. **权重**：按 `pack.json` 中记录的相对结构放到 `weights/` 下，例如
   - `weights/data/t391_cascade/new_mbz3/nnUNet_results/Dataset46X_*/nnUNetTrainerDA5_250epochs__nnUNetPlans__2d/fold_0/checkpoint_final.pth`（SAX2D）
   - `weights/data/t391_cascade/nnUNet_results/Dataset4XX_*/nnUNetTrainerDA5_250epochs__nnUNetPlans__*/fold_0/checkpoint_final.pth`（SAX3D / LAX2D / LAX3D）

   `pack.json` 里写的是上游服务器的绝对路径。`case_worker.py` 会把其中 `/weights/` 之后的部分重新挂到 `SEGVOT_WEIGHTS_ROOT`（默认 `<repo>/weights`）下，每个 slot/arm 选中的 checkpoint 不变。上游包不含权重，缺少权重时该病例记为 missing_weights。
5. 设置环境变量：

```bash
export SEGVOT_ROOT=/path/to/SegVotSDFR
export REPRO_RAW_ROOT=/path/to/raw/data     # 若影像已放在 $SEGVOT_ROOT/data 可省略
export SEGVOT_PYTHON=python
cd "$SEGVOT_ROOT"
```

### 第 1 步：Stage I 推理与投票

单例（腹部，需要 GPU）：

```bash
bash scripts/run_stage1_case.sh --method new_mbz3 --case-id amos_ct_0001_liver --gpu 0
# MM-WHS：一个体数据一次推理，写出 LV / LVM / RV 三个病例
bash scripts/run_stage1_case.sh --method new_mbz3 --mmwhs-vol mr_train_1001 --gpu 0
```

批量（GPU 0–3，按 queue.json 调度，同时在后台计算 HD95/ASSD）：

```bash
bash scripts/run_stage1_fleet.sh
```

**Stage I 输出**（输出根目录 S1 = `outputs/stage1_new_mbz3_with_tta`，可用 `SEGVOT_STAGE1_OUT` 修改）：

| 路径 | 内容 |
|---|---|
| `S1/new_mbz3/cases/<case_id>/<organ>_ge14.npz` | 投票结果 npz。腹部 organ 取 liver / spleen / rkidney，LiTS 固定为 `liver_ge14.npz`；MM-WHS 为 `LV_ge14.npz` / `LVM_ge14.npz` / `RV_ge14.npz`。数组包括 `ge1`、`ge2`、`ge3`、`ge4`、`vote_k`、`free`、`sax2d`、`sax3d`、`lax2d`、`lax3d` |
| `S1/new_mbz3/cases/<case_id>/score.json` | 状态、数据集、器官、`original`（原始影像编号）、各 ge 与各模型的 Dice、gate 等 |
| `S1/new_mbz3/cases/<case_id>/infer_meta.json` | 腹部病例的窗口与 ROI 信息 |
| `S1/new_mbz3/cases/<case_id>/crop_ts_0000.nii.gz` | TotalSeg 窗口裁剪（腹部） |
| `S1/new_mbz3/cases/<case_id>/sax2d/`、`sax3d/` | `direct_mirror.nii.gz`、`direct_nomirror.nii.gz`、`tta_mirror.nii.gz`、`gate.json`（输入是 `crop_ts_0000.nii.gz`） |
| `S1/new_mbz3/cases/<case_id>/lax2d_lax_cor/`、`lax2d_lax_sag/`、`lax3d_lax_cor/`、`lax3d_lax_sag/` | `crop_0000.nii.gz`（该方向的输入），以及 `direct_mirror.nii.gz`、`direct_nomirror.nii.gz`、`tta_mirror.nii.gz`、`gate.json` |
| `S1/new_mbz3/volumes/<original>/` | MM-WHS 体数据级中间结果：`crop_ts_0000.nii.gz`、`sax2d/`、`sax3d/`、`lax*_lax_*/`、`score.json` |
| `S1/new_mbz3/results.csv` | 逐例追加的 Dice 汇总 |
| `S1/new_mbz3/manifest.jsonl` | 逐例记录 |
| `S1/new_mbz3/logs/` | fleet 启动的各作业日志 |
| `outputs/stage1_eval/per_case_dice_hd95_assd.csv`、`means.json` | `metrics_hdassd.py` 的 HD95/ASSD 汇总 |
| `logs/fleet.out`、`logs/hdassd.out`、`logs/fleet.log`、`STATUS.json` | 调度日志与状态 |

跳过的病例只写 `score.json`（status 为 missing_weights、missing_data、missing_totalseg、empty_window 或 failed）。

### 第 2 步：投票结果接到 Stage II

Stage II 批量驱动 `code/stage2/run_882_batch.py` 直接读取第 1 步的结果：

- 从 `S1/new_mbz3/cases/<case_id>/score.json` 读取 `original`，定位原始影像和 GT；
- 从同目录的 `<organ>_ge14.npz` 读取 `ge1`、`ge2`、`ge3`，按原始影像的数组形状对齐（方形视野 `shape[0]==shape[2]` 时强制 `transpose(2,1,0)`），写成 NIfTI；
- 检查嵌套关系 ge3 ⊆ ge2 ⊆ ge1，不满足就报错。

写出的 prepared 文件位于 `outputs/stage2_v71_new_mbz3_vote2/runs_882/<case_id>/prepared/`：

| 文件 | 含义 |
|---|---|
| `ge1.nii.gz` | VoteUnion（至少 1 票） |
| `ge2.nii.gz` | Vote2（至少 2 票），Stage II 的粗分割输入 |
| `ge3.nii.gz` | Vote3+（至少 3 票） |
| `vote2_official.nii.gz` | ge2 的备份副本 |
| `config.json` | 该数据集的配置（由 `code/stage2/configs/<dataset>.json` 复制，并按数据集调高 max_crop_voxels 等上限） |

对应关系：ge1 = VoteUnion，ge2 = Vote2，ge3 = Vote3+。

### 第 3 步：Stage II 精修

882 例批量（CPU）：

```bash
bash scripts/run_stage2_batch.sh
# 等价于：
cd code/stage2 && python run_882_batch.py [--out DIR] [--pack DIR] [--results-csv CSV] \
    [--case-list CSV] [--raw-root DIR] [--workers N] [--only-cases id1,id2]
```

`run_882_batch.py` 开始时会校验 results.csv 的 md5 是否为 `614d9341...`，清单的 md5 是否为 `16da48dd...`，并确认清单有 882 行。如果 Stage I 的 results.csv 是重新生成的，md5 会不同，这时可以加 `--skip-input-md5-check`；882 行的检查始终保留。

单例（已有影像和 ge1/ge2/ge3 NIfTI 时）：

```bash
bash scripts/run_stage2_refine.sh \
  --image /path/to/image.nii.gz \
  --ge1 /path/to/ge1.nii.gz --ge2 /path/to/ge2.nii.gz --ge3 /path/to/ge3.nii.gz \
  --config "$SEGVOT_ROOT/code/stage2/configs/amos_ct.json" \
  --out "$SEGVOT_ROOT/outputs/stage2_demo/case001"
```

`--out` 必须是空目录，否则 `refine.py` 会拒绝覆盖已冻结的结果。配置文件：`amos_ct.json`、`amos_mri.json`、`lits_liver_ct.json`、`liver_mri.json`、`mmwhs_mri.json`、`amos_0013_legacy.json`，都在 `code/stage2/configs/` 下。

按清单批量（manifest 列为 case_id, organ, image, ge1, ge2, ge3, config[, labels, assume_mm]）：

```bash
cd code/stage2 && python batch.py --manifest examples/batch_manifest.csv --out "$SEGVOT_ROOT/outputs/stage2_manifest_run"
```

**Stage II 单例输出**（`refine.py` 的 `--out` 目录；批量为 `runs_882/<case_id>/predictions/`）：

| 文件 | 内容 |
|---|---|
| `ge2.nii.gz` | 输入的 Vote2（对齐后） |
| `main_A.nii.gz` | 主分支 Main A |
| `aux_B.nii.gz` | 辅助分支 Auxiliary B |
| `refined.nii.gz` | 仲裁后的最终输出（guarded） |
| `anchors.nii.gz` | 受保护的锚点 |
| `diagnostics.json` | selected、changes_vs_ge2、changes_vs_main、anchors_preserved、arbitration、warnings 等 |
| `freeze.json` | 输入、输出和源码的 sha256，`truth_read=false` |
| `fields_crop.npz` | 仅当配置 `save_fields` 为真时写出 |

**Stage II 批量输出**（S2 = `outputs/stage2_v71_new_mbz3_vote2`）：

```
S2/runs_882/<case_id>/prepared/{ge1,ge2,ge3,vote2_official}.nii.gz, config.json
S2/runs_882/<case_id>/predictions/{ge2,main_A,aux_B,refined,anchors}.nii.gz, diagnostics.json, freeze.json
S2/runs_882/<case_id>/result.json
S2/runs_882/<case_id>/metrics.csv
S2/runs_882/<case_id>/refine_stdout.txt, refine_stderr.txt, eval_stdout.txt, eval_stderr.txt
S2/logs/per_case_timing.csv
S2/tables/run882_status.json
```

### 第 4 步：评估

批量驱动在每例精修后会自动调用 `evaluate.py`，写出 `metrics.csv`。单独评估某一例：

```bash
bash scripts/run_stage2_evaluate.sh --predictions <predictions_dir> --gt <gt.nii.gz> \
    --gt-labels 6 --csv <predictions_dir>/../metrics.csv
```

`--predictions` 指向含 `freeze.json` 的目录。`evaluate.py` 先核验 freeze，再读取 GT，对 ge2、main_A、aux_B、refined 分别计算 Dice、precision、recall、ASSD、HD95 等。GT 标签：AMOS spleen=1、right kidney=2、liver=6；LiTS 只取 1；MM-WHS LV=500、LVM=205、RV=600。

Stage I 的 HD95/ASSD 由 `code/stage1/metrics_hdassd.py` 计算（`run_stage1_fleet.sh` 会以 `--watch` 方式启动它）。

### 可选：用已保存的 prepared 重跑 Stage II（不需要 Stage I 的 npz）

```bash
python scripts/rerun_stage2_from_prepared.py --case amos_ct_0001_liver \
    --arch <runs_882 目录> --raw-root <原始影像根> --out <输出目录>
python scripts/rerun_stage2_from_prepared.py --all
```

默认读取 `outputs/stage2_v71_new_mbz3_vote2/runs_882/<case>/prepared/`，结果写到 `repro_runs/stage2_v71/<case>/`，并与归档的 predictions 比较掩膜是否一致。本工程没有附带归档的 prepared 输出，需要先运行第 3 步，或用 `--arch` 指向已有的归档。

### 工程验证（只用合成数据）

```bash
cd code/stage2
python validation/reproduce.py --out "$SEGVOT_ROOT/outputs/validation_smoke"
```

它会运行 synthetic_3d、lits_phantom、liver_mri_phantom 三组合成病例。`validation/fixtures/` 中的小型合成数据已随工程提供。

## 输入输出摘要

| 阶段 | 输入 | 输出 |
|---|---|---|
| Stage I | 原始影像、TotalSeg 缓存、pack.json、权重、882 例清单 | `cases/<case_id>/<organ>_ge14.npz`（ge1–ge4 等）、`score.json`、`results.csv` |
| 投票结果 → Stage II | `cases/<case_id>/` 下的 `score.json` 和 `*_ge14.npz` | `runs_882/<case_id>/prepared/{ge1,ge2,ge3}.nii.gz` |
| Stage II | 影像、prepared ge1/ge2/ge3、config.json | `predictions/{ge2,main_A,aux_B,refined,anchors}.nii.gz`、`diagnostics.json`、`freeze.json` |
| 评估 | predictions/ 与 GT | `metrics.csv`（Dice / HD95 / ASSD 等） |

## 代码与论文表述的差异（以代码为准）

1. 代码中的 ge1 / ge2 / ge3 / ge4 对应论文的 VoteUnion / Vote2 / Vote3+ / Vote4。Stage II 的粗分割输入是 ge2（Vote2）。
2. 守护与回退规则以 `refine.py` 和 `guarded_sdf/` 的实现为准，整理时没有按论文文字修改代码。
3. 上游包不含权重和 Stage I 的大型输出，因此无法只靠本工程端到端重跑 Stage I。
