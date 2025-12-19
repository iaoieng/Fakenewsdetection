# 虚假新闻检测：基于深度语义理解与传统特征工程的对比研究

本项目实现了基于 TF-IDF + SVM 和 BERT 的虚假新闻检测系统，对比分析传统机器学习方法与深度学习方法在虚假新闻检测任务上的性能差异。

## 快速开始

### 5分钟快速上手

#### 1. 安装依赖

```bash
pip install -r requirements.txt
```

#### 2. 准备数据

**方式一：使用单个合并文件**

将 FakeNewsNet 数据集（CSV格式）放置到 `data/` 目录下，确保文件名为 `fakenewsnet_dataset.csv`。

数据文件应包含以下列：
- `title`: 新闻标题
- `text`: 新闻正文  
- `label`: 标签（0=真实新闻，1=虚假新闻）

**方式二：使用多个数据文件（推荐）**

如果您有多个分开的数据文件（如 `gossipcop_fake.csv`, `gossipcop_real.csv`, `politifact_fake.csv`, `politifact_real.csv`），请将它们放置到 `data/` 目录下，然后运行：

```bash
python merge_datasets.py
```

该脚本会自动合并所有数据文件并添加标签，生成 `fakenewsnet_dataset.csv`。

**注意**：如果数据文件缺少 `text` 列，脚本会自动使用 `title` 作为文本内容。

#### 3. 运行实验

**Windows:**
```bash
run_experiment.bat
```

**Linux/Mac:**
```bash
chmod +x run_experiment.sh
./run_experiment.sh
```

**或直接运行:**
```bash
python main.py
```

#### 4. 查看结果

实验完成后，结果将保存在 `results/` 目录：
- `SVM_confusion_matrix.png` - SVM混淆矩阵
- `BERT_confusion_matrix.png` - BERT混淆矩阵
- `model_comparison.png` - 模型性能对比图
- `evaluation_report.txt` - 详细评估报告

## 项目结构

```
fake_news_detection/
├── data/                    # 数据目录
│   └── fakenewsnet_dataset.csv
├── models/                  # 模型保存目录
│   ├── svm_model.pkl
│   ├── tfidf_vectorizer.pkl
│   └── bert_model/
├── results/                 # 结果保存目录
│   ├── SVM_confusion_matrix.png
│   ├── BERT_confusion_matrix.png
│   ├── model_comparison.png
│   └── evaluation_report.txt
├── logs/                    # 训练日志目录
├── src/                     # 源代码目录
│   ├── __init__.py
│   ├── data_processing.py   # 数据处理模块
│   ├── baseline_model.py    # 基线模型（TF-IDF + SVM）
│   ├── bert_model.py        # BERT模型
│   ├── evaluation.py        # 评估模块
│   └── utils.py             # 工具函数
├── config.py                # 配置文件
├── main.py                  # 主程序
├── requirements.txt         # 依赖包
└── README.md                # 说明文档
```

## 环境要求

- Python 3.8+
- CUDA（可选，用于GPU加速BERT训练）

## 详细安装说明

### 1. 克隆或下载项目

```bash
git clone <repository-url>
cd fake_news_detection
```

### 2. 安装依赖

```bash
pip install -r requirements.txt
```

### 3. GPU加速设置（可选但推荐）

**检查GPU环境：**
```bash
python check_environment.py
```

**如果检测到GPU但PyTorch是CPU版本：**

- **Windows:** 运行 `install_gpu_pytorch.bat`（如果存在）
- **Linux/Mac:** 运行 `chmod +x install_gpu_pytorch.sh && ./install_gpu_pytorch.sh`（如果存在）
- **或手动执行:**
  ```bash
  pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
  ```

**验证安装：**
```bash
python check_environment.py
```
确认显示 "CUDA可用: True" 表示安装成功。

## 使用方法

### 基本使用

直接运行主程序：

```bash
python main.py
```

程序会自动检测GPU并使用GPU加速（如果可用）。

### 配置说明

主要配置在 `config.py` 文件中，可以修改以下参数：

- **数据相关**：
  - `MAX_SAMPLES`: 最大采样数量（默认10000）
  - `RAW_DATA_PATH`: 数据文件路径

- **基线模型参数**：
  - `TFIDF_MAX_FEATURES`: TF-IDF最大特征数（默认3000）
  - `TFIDF_NGRAM_RANGE`: N-gram范围（默认(1,1)）

- **BERT模型参数**：
  - `BERT_MODEL_NAME`: 预训练模型名称（默认'bert-base-uncased'）
  - `MAX_LENGTH`: 最大序列长度（默认256）
  - `BATCH_SIZE`: 批次大小（默认32）
  - `LEARNING_RATE`: 学习率（默认3e-5）
  - `NUM_EPOCHS`: 训练轮数（默认1）

- **数据划分**：
  - `TRAIN_RATIO`: 训练集比例（默认0.7）
  - `VAL_RATIO`: 验证集比例（默认0.15）
  - `TEST_RATIO`: 测试集比例（默认0.15）

## 模块说明

### 1. 数据处理模块 (`data_processing.py`)

`DataProcessor` 类负责：
- 数据加载和清洗
- 文本预处理（为基线模型和BERT模型分别处理）
- 数据集划分

**主要方法**：
- `load_data()`: 加载数据
- `clean_data()`: 清洗数据
- `sample_data()`: 数据采样
- `prepare_baseline_data()`: 为基线模型准备数据
- `split_data()`: 划分数据集

### 2. 基线模型模块 (`baseline_model.py`)

`BaselineModel` 类实现 TF-IDF + SVM 基线模型：

**主要方法**：
- `train()`: 训练模型
- `predict()`: 预测
- `evaluate()`: 评估模型
- `save()` / `load()`: 保存/加载模型

### 3. BERT模型模块 (`bert_model.py`)

`BERTModel` 类实现 BERT 微调：

**主要方法**：
- `prepare_datasets()`: 准备tokenized数据集
- `train()`: 训练模型
- `predict()`: 预测
- `evaluate()`: 评估模型
- `save()` / `load()`: 保存/加载模型

### 4. 评估模块 (`evaluation.py`)

`Evaluator` 类提供评估和可视化功能：

**主要方法**：
- `plot_confusion_matrix()`: 绘制混淆矩阵
- `compare_models()`: 对比两个模型的性能
- `generate_report()`: 生成评估报告
- `error_analysis()`: 错误分析

## 输出结果

运行完成后，在 `results/` 目录下会生成：

1. **SVM_confusion_matrix.png**: SVM模型混淆矩阵
2. **BERT_confusion_matrix.png**: BERT模型混淆矩阵
3. **model_comparison.png**: 两个模型的性能对比图
4. **evaluation_report.txt**: 详细的评估报告

## 预期结果

根据实验设计，预期结果如下：

| 模型架构 | 准确率 (Accuracy) | F1-Score | 训练耗时 |
|----------|-------------------|----------|----------|
| SVM (基线) | 85% - 90% | 0.85-0.88 | < 2 分钟 (CPU) |
| BERT (核心) | 92% - 96% | 0.91-0.94 | ~25-30 分钟 (GPU) |

## 常见问题

### Q: 数据文件在哪里获取？
A: 可以从 GitHub 仓库 https://github.com/KaiDMML/FakeNewsNet 下载预处理版本。

### Q: 没有GPU可以运行吗？
A: 可以，但BERT训练会较慢。建议使用Google Colab的免费GPU。

### Q: 如何启用GPU加速？
A: 
1. **检查GPU环境**：运行 `python check_environment.py` 查看当前状态
2. **如果检测到GPU但PyTorch是CPU版本**：
   - Windows: 运行 `install_gpu_pytorch.bat`（如果存在）
   - Linux/Mac: 运行 `chmod +x install_gpu_pytorch.sh && ./install_gpu_pytorch.sh`（如果存在）
   - 或手动执行: `pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121`
3. **验证安装**：运行 `python check_environment.py`，确认显示 "CUDA可用: True"
4. **运行实验**：`python main.py` 会自动使用GPU加速

### Q: 如何修改实验参数？
A: 编辑 `config.py` 文件中的相应参数。

### Q: 训练需要多长时间？
A: 
- SVM模型：< 2分钟（CPU）
- BERT模型：20-30分钟（GPU），数小时（CPU）

## 注意事项

1. **数据格式**：确保数据文件包含 `title`, `text`, `label` 列
2. **GPU使用**：BERT训练建议使用GPU，如果没有GPU，训练时间会显著增加
3. **内存要求**：BERT模型需要较大内存，建议至少8GB RAM
4. **数据采样**：如果数据集很大（>10000条），会自动采样以加快实验速度

## 故障排除

### 问题1：找不到数据文件
- 检查 `data/` 目录下是否有数据文件
- 确认 `config.py` 中的 `RAW_DATA_PATH` 设置正确
- 如果使用多个数据文件，确保先运行 `python merge_datasets.py` 合并数据

### 问题2：CUDA out of memory
- 减小 `BATCH_SIZE`（在 `config.py` 中）
- 减小 `MAX_LENGTH`（在 `config.py` 中）
- 减少训练样本数量

### 问题3：模型训练很慢
- 确保使用GPU（运行 `python check_environment.py` 检查）
- 如果PyTorch是CPU版本，安装CUDA版本（见上方GPU加速设置）
- 减少训练样本数量
- 减少 `NUM_EPOCHS`

### 问题4：PyTorch版本兼容性问题
- 如果遇到 `evaluation_strategy` 错误，确保使用最新版本的 transformers
- 如果遇到 `pin_memory` 警告，代码已自动处理，可忽略

## 引用

本项目基于以下研究：
- 使用 FakeNewsNet 数据集进行虚假新闻检测
- 对比 TF-IDF + SVM 和 BERT 两种方法
- 详细实验设计见 `实验设计与论文撰写.md`

## 许可证

本项目仅供学习和研究使用。

## 联系方式

如有问题或建议，请提交 Issue。
