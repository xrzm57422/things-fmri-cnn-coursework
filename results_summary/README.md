# 结果文件与来源

## baseline：首轮正式结果

本目录文件按原下载版本复制，未修改数值：

- `scores.csv`：480 条条件成绩。
- `paired_deltas.csv`：240 条 OOD−ID 配对差值。
- `per_subject_summary.csv`：24 组被试汇总。
- `COMPLETE.json`：服务器正式运行完成计数。
- `contract.json`：实验配置、输入指纹及运行版本。
- `diagnostics_audit.json`：本地读取服务器诊断归档所得的审计摘要。
- `prediction_raw.png`、`prediction_pca256.png`：原输出图。

已核验条件组合、计数、差值计算与汇总一致性。重新计算诊断和核对输入指纹需要服务器保存的原始响应、特征、完整预测数组及逐单元诊断归档。`contract.json` 记录正式运行时的代码哈希，`diagnostics_audit.json` 记录原诊断归档的哈希；本次发布文件的校验值见根目录 `FILES_SHA256.txt`。

## imagewise：补充空间评价的截图转录

`spatial_summary_transcribed.csv` 来自服务器逐被试汇总截图，包含原始特征条件的 3 被试 × 2 CNN × 2 条件，共 12 行；每行是十次划分的均值，数值保留四位小数。

字段：`matched_r` 为同图空间相关，`wrong_all_r` 为全错配平均相关，`margin_all` 为两者之差，`margin_same_category` 为同图减同类别错配相关。差值列也直接转录自截图。该表的范围为原始特征条件。

这份四位小数转录表用于描述性汇总，完整空间 CSV 待取回核验。空间指标衡量单张图片跨体素的模式相似性，首轮指标衡量单个输出维度跨图片的变化；两者使用相同的模型和预测数组。
