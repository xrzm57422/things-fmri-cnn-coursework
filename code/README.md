# 实验运行说明

实验在 Linux 环境执行。以下命令用于在新目录部署实验，原基线单独保留。已完成的结果见 `results_summary/`。

## 安装

从仓库根目录进入 `code`。需要 Conda、Python 3.11、可用于特征提取的 NVIDIA GPU，以及足够存放数据和缓存的磁盘空间。建议预留约 150 GiB，实际需求随缓存而变。

```bash
cd code
CONDA_BIN="$(conda info --base)/bin/conda" bash setup_env.sh
```

环境建立于 `tools/neuro_cnn_py311`，固定 PyTorch 2.5.1、torchvision 0.20.1（CUDA 11.8），其余依赖见 `requirements.txt`。安装脚本默认从 PATH 查找 Conda，也可显式指定 `CONDA_BIN`。

## 准备数据

```bash
bash server.sh download-fmri
bash server.sh download-images
bash server.sh download-weights
```

脑数据约 43 GB、图片压缩包约 5 GB。下载前阅读 [THINGS 数据发布页](https://plus.figshare.com/articles/dataset/20492835) 与 [原始图片发布页](https://osf.io/jum2f/) 的许可。下载器核对文件大小与校验值，检查通过后再解压。

图片压缩包如需密码，阅读下载到 `data/image_archives/` 的发布者说明，随后在服务器交互输入：

```bash
read -r -s -p '输入发布者提供的图片解压密码: ' THINGS_ZIP_PASSWORD
echo
export THINGS_ZIP_PASSWORD
bash server.sh unpack-images
unset THINGS_ZIP_PASSWORD
bash server.sh inspect
```

预期目录为 `data/raw/betas_csv/sub-01_ResponseData.h5` 及三名被试对应的刺激、体素元数据；原始图片位于 `data/images/`，权重位于 `weights/`。使用实验实际呈现的原始刺激，按图片文件名匹配。inspect 预期每名被试包含 8640 张主图片、720 类。

## 试运行与正式实验

先根据服务器规则确认可使用的 GPU，再启动：

```bash
nvidia-smi
read -r -p '输入获准使用的 GPU 编号: ' GPU_ID
export CUDA_VISIBLE_DEVICES="$GPU_ID"
bash run_pipeline.sh pilot
# pilot 成功后再运行正式实验
bash run_pipeline.sh formal
```

推荐在 tmux 中运行。pilot 为 4 个配对单元、8 条条件成绩；formal 为 240 个配对单元、480 条条件成绩。完成标记分别为 `results/pilot/COMPLETE.json` 和 `results/formal/COMPLETE.json`。特征提取使用 GPU，回归主要使用 CPU。默认 CPU 线程上限为 8。

`configs/formal.json` 固定了类别划分、整数随机种子、正则化搜索范围和诊断配置。参数选择使用验证集，测试集用于最终评价。

## 补充逐图片空间相关

对已保存的正式预测计算空间相关：

```bash
tools/neuro_cnn_py311/bin/python analyze_imagewise.py --out results/imagewise_v1 --threads 8
```

运行需要原正式结果、预测数组及 `work/prepared` 等服务器输入。每次使用新的输出目录，脚本会检查目录是否已存在。

脚本分析全部 120 个 forward 配对单元：原维与 PCA256、三名被试、两个 CNN、十次划分。对 480 张测试图形成预测—真实的跨体素相关矩阵：对角线为同图，非对角线为错配；每图含 479 个全错配、1 个同类别错配和 478 个异类别错配候选。默认不保存完整相关矩阵。

输出包括 `per_subject_summary.csv`、`cell_summary.csv`、`paired_deltas.csv`、逐图片 CSV、图表和 `analysis_contract.json`。bootstrap 区间描述固定模型和固定候选池下的类别抽样变化。常数向量相关保留为 NaN 并记录有效计数。

## 软件检查

```bash
tools/neuro_cnn_py311/bin/python -m unittest discover -s tests -v
```

测试使用合成数据，检查协议、HDF 索引对齐和空间相关实现。真实实验的运行记录与结果核验情况见根目录 README 和结果来源说明。
