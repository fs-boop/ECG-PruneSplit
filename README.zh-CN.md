# ECG-PruneSplit 中文复现指南

本项目整理了十二导联心电端云协同推理的主算法。先对 ResNet1D-34 做全局结构化剪枝，再从同一个 Step1 模型出发，对 Stem 和 16 个残差块分别进行反馈式剪枝，最后依据验证集性能、计算成本和传输成本选择模型与切分点。

## 1. 快速核对论文结果

在项目根目录运行以下命令。只需要 Python 3.9 或更新版本，无需安装 PyTorch 或下载心电数据。

```bash
python replay.py --verify
python replay.py --rate 137500 --gamma 5 --stat median --branches
```

第一条命令根据归档的分类指标和成本复算 17 条分支的 226 次尝试，预期接受 219 次、回退 7 次。随后从 243 行候选中筛选可行配置，逐一核对 27 个场景的最优模型、预测时延和直接穷举结果。

第二条命令列出各分支的优胜模型。上传速率为 137,500 B/s、边缘计算时延倍率为 5、按帧大小中位数计算时，选中 `B_Block08_D13_R0_A13`，中位帧长 758 B，预测时延 32.925351 ms。将速率调为 731,250 B/s 后，选中 `B_Block01_D12_R0_A12`，预测时延 16.872548 ms。

## 2. 核对真实模型

项目包含全局剪枝后的 Step1 和两个入选模型，权重合计约 7 MiB。以下是 Linux CPU 环境的安装和测试命令。

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.5.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python evaluate.py
python -m unittest discover -s tests -v
```

安装依赖后，也可执行 `make check` 一次完成回放、单元测试和合成输入检查。不带数据路径时，程序使用固定种子的合成输入检查完整模型和拆分模型的输出，以及 ECF2 编解码前后的逐字节一致性。若需重算真实分类指标，请从 [PhysioNet 获取 PTB-XL 1.0.3](https://physionet.org/content/ptb-xl/1.0.3/)，解压后将下方路径替换为包含 `ptbxl_database.csv` 和 `records500/` 的目录。预处理缓存约需 5 GB。

```bash
python -m pip install -r requirements-data.txt
python prepare.py --source-root /path/to/ptb-xl-1.0.3 --output data
python evaluate.py --data data
```

按原始分折，训练集 16,684 条，验证集 2,085 条，保留测试集 2,080 条。仅使用训练集拟合标准化参数。下表均为第 9 折验证结果。

| 模型 | 参数量 | 准确率 | 宏平均召回率 | 宏平均 F1 |
|---|---:|---:|---:|---:|
| Step1 | 620,336 | 92.4700% | 84.0681% | 84.5169% |
| Block01 第 12 轮 | 599,635 | 92.6139% | 85.0200% | 84.6278% |
| Block08 第 13 轮 | 513,999 | 90.6475% | 82.2428% | 81.1397% |

## 3. 重新运行剪枝

先用附带的 Step1 权重重跑单条分支。省略 `--cuts Block08` 可运行全部 17 条分支。每次使用新的输出目录。

```bash
python feedback.py --data data --cuts Block08 --out runs/block08
python replay.py --candidates runs/block08/candidates.csv --branches
```

如需从头训练，先安装与显卡驱动匹配的 CUDA 版 PyTorch，再执行以下命令。完整训练和逐通道评分计算量较大。重新训练及本机计时可能改变入选配置。

```bash
python train.py --data data --device cuda --out runs/train
python feedback.py --data data --device cuda --step1 runs/train/Step1.pt --out runs/all
python replay.py --candidates runs/all/candidates.csv --branches
```

[实验协议和文件来源](PROTOCOL.md)列出了标签映射、评分公式、筛选阈值与停止条件。候选生成使用未压缩特征大小。最终选择沿用实验五 V0.7a 的计时口径，包括编解码成本。表中时延为预测值，设备端实测时延和能耗需单独验证。项目仅用于研究。
