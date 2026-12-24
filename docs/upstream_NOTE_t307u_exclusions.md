# t307u 重新打包说明

整理时间：2026-12-13（Asia/Shanghai）
本包路径：`/data/zhengquanxin/t307u_repro_new_mbz3_stage2_v71_noabl_no3model_20261213/`

来源包：`/data/zhengquanxin/t303u_repro_new_mbz3_stage2_v71_noweights_20261211/`。来源包未改动、未删除。

按 2026-12-13 的要求，下面两个输出目录没有放入本包：

- `outputs/stage2_v71_ablation/`（消融逐例输出，来源包中约 5.2G）
- `outputs/stage2_v71_3model/`（四个三模型组合的逐例输出，来源包中约 4.2G）

其余内容从来源包复制。消融和三模型的代码仍保留在 `code/ablation/` 和 `code/model3/`。
`docs/README.md` 仍是来源包的说明，其中目录列表还写着上述两个输出目录；以本说明为准，这两个目录不在本包内。

本包仍不含模型权重，也不含 with-TTA 和 pure-direct no-TTA 输出树。
