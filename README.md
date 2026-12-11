# RRAM MVM Noise & Matrix-Metric Analysis

新增从头训练对照：[Olivetti Hardware-aware training](experiments/checkerboard_inpainting_hat/README.md)。运行 `python experiments/checkerboard_inpainting_hat/run.py`，平行比较 unaware / HAT 与训练后 Peak Clipping 的四种组合。

新增应用实验：[Olivetti 棋盘格缺失像素补全](experiments/checkerboard_inpainting/README.md)。
运行 `python experiments/checkerboard_inpainting/run.py`，比较不优化与 Peak Clipping 的两层 32×32 矩阵映射。

RRAM 差分电导矩阵-向量乘法（MVM）读写噪声仿真、抗噪映射与矩阵结构指标（MRM / RPR）分析代码库。

## 目录结构

核心公共逻辑放在 `rram_mvm/`，每个实验的代码、CSV 数据和图表统一放在各自的 `experiments/<实验名>/` 目录中：

```text
RRAM_MVM_n2/
├── run_all.py                      # 统一实验入口（支持全量或按需运行）
├── rram_mvm/                       # 核心公共库
│   ├── config.py                   # 共享物理参数、随机种子与路径
│   ├── matrices.py                 # 矩阵生成（Gaussian/Bernoulli/Hadamard/Uniform）与 MRM/RPR 计算
│   ├── simulation.py               # 差分电导缩放、读写噪声 MVM 仿真、Pearson 相关系数与 SNDR
│   ├── noise_mapping.py            # Peak Clipping 抗噪映射算法
│   ├── plotting.py                 # 统一出版级 Matplotlib 样式、配色与 PNG/PDF 导出
│   └── io_utils.py                 # CSV 写入与目录工具
└── experiments/                    # 按实验分目录（每个目录包含 run.py、data/、figures/）
    ├── noise_sweep/                # 写入噪声标准差扫描（32×32 Gaussian / Bernoulli）
    │   ├── run.py
    │   ├── data/
    │   └── figures/
    ├── matrix_scale/               # 矩阵规模缩放对比（N = 2..32，Gaussian / Bernoulli / Hadamard）
    │   ├── run.py
    │   ├── data/
    │   └── figures/
    ├── predict_sndr/               # MRM 与 RPR 预测 SNDR 的分组交叉验证对比
    │   ├── run.py
    │   ├── data/
    │   └── figures/
    ├── svd_truncation/             # 32×32 高斯矩阵小奇异值截断实验
    │   ├── run.py
    │   ├── data/
    │   └── figures/
    ├── noise_mapping/              # Peak Clipping 与 SVD 截断对比实验
    │   ├── run.py
    │   ├── data/
    │   └── figures/
    └── metric_correlations/        # 试次级 MRM/RPR 与 SNDR 相关性及自助法置信区间
        ├── run.py
        ├── data/
        └── figures/
```

## 运行方式

```bash
# 查看可用实验列表
python run_all.py --list

# 运行全部 6 组实验
python run_all.py

# 只运行指定实验
python run_all.py --only matrix_scale predict_sndr

# 直接运行单个实验脚本（或使用 -m 方式）
python experiments/noise_sweep/run.py --families Gaussian Bernoulli --size 32
python experiments/noise_mapping/run.py
python -m experiments.svd_truncation.run
```

`noise_mapping` 用同一张 32×32 高斯矩阵、100 条输入和 200 次配对噪声试次比较 Peak Clipping 与 SVD 截断。两种方法的调节参数不同，合图横轴统一为相对矩阵改变量 `||M̃−M||F / ||M||F`，三列依次为 RPR、correlation 和 SNDR；另有以设计 NL 倍数为横轴的 Peak Clipping 单独图。Peak Clipping 的设计 NL 从 0 到实际 NL 的 3 倍；SVD 截断阈值从 0 到原始最大奇异值的 30%。旧输入感知方法及旧图、数据已移至 `archive/noise_mapping_legacy/`，不参与当前实验。

## 环境与依赖

- Python >= 3.10

```bash
pip install -r requirements.txt
```

## 协作约定

- 新增实验请在 `experiments/<新实验名>/` 下按 `run.py` + `data/` + `figures/` 结构独立建目录。
- 公共算法、仿真与绘图工具统一放在 `rram_mvm/`。
- 开发前先 `git pull`，建议在新分支上开发后再合并到 `main`。
