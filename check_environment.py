"""
环境检查脚本
"""
import sys
import torch

print("=" * 60)
print("环境检查报告")
print("=" * 60)

# Python版本
print(f"\nPython 版本: {sys.version.split()[0]}")

# PyTorch信息
print(f"\nPyTorch 版本: {torch.__version__}")
print(f"CUDA 可用: {torch.cuda.is_available()}")

if torch.cuda.is_available():
    print(f"CUDA 版本: {torch.version.cuda}")
    print(f"cuDNN 版本: {torch.backends.cudnn.version()}")
    print(f"\nGPU 信息:")
    print(f"  GPU 数量: {torch.cuda.device_count()}")
    for i in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(i)
        print(f"  GPU {i}: {props.name}")
        print(f"    显存: {props.total_memory / 1024**3:.2f} GB")
        print(f"    计算能力: {props.major}.{props.minor}")
else:
    print("\n未检测到GPU，将使用CPU")
    print("提示: 如果系统有GPU，可能需要安装CUDA版本的PyTorch")

# 依赖包版本
print("\n" + "=" * 60)
print("依赖包版本")
print("=" * 60)

try:
    import pandas as pd
    print(f"pandas: {pd.__version__}")
except:
    print("pandas: 未安装")

try:
    import numpy as np
    print(f"numpy: {np.__version__}")
except:
    print("numpy: 未安装")

try:
    import sklearn
    print(f"scikit-learn: {sklearn.__version__}")
except:
    print("scikit-learn: 未安装")

try:
    import transformers
    print(f"transformers: {transformers.__version__}")
except:
    print("transformers: 未安装")

try:
    import datasets
    print(f"datasets: {datasets.__version__}")
except:
    print("datasets: 未安装")

try:
    import matplotlib
    print(f"matplotlib: {matplotlib.__version__}")
except:
    print("matplotlib: 未安装")

try:
    import seaborn
    print(f"seaborn: {seaborn.__version__}")
except:
    print("seaborn: 未安装")

print("\n" + "=" * 60)
print("检查完成")
print("=" * 60)

