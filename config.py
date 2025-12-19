"""
配置文件：定义实验参数和路径
"""
import os

# 项目根目录
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))

# 数据路径
DATA_DIR = os.path.join(PROJECT_ROOT, 'data')
RAW_DATA_PATH = os.path.join(DATA_DIR, 'fakenewsnet_dataset.csv')

# 模型保存路径
MODEL_DIR = os.path.join(PROJECT_ROOT, 'models')
SVM_MODEL_PATH = os.path.join(MODEL_DIR, 'svm_model.pkl')
TFIDF_VECTORIZER_PATH = os.path.join(MODEL_DIR, 'tfidf_vectorizer.pkl')
BERT_MODEL_PATH = os.path.join(MODEL_DIR, 'bert_model')

# 结果保存路径
RESULTS_DIR = os.path.join(PROJECT_ROOT, 'results')
LOGS_DIR = os.path.join(PROJECT_ROOT, 'logs')

# 数据预处理参数
MAX_SAMPLES = 10000  # 如果数据量大于此值，进行采样
RANDOM_STATE = 42

# 基线模型参数
TFIDF_MAX_FEATURES = 3000
TFIDF_NGRAM_RANGE = (1, 1)

# BERT模型参数
BERT_MODEL_NAME = 'bert-base-uncased'
MAX_LENGTH = 256
BATCH_SIZE = 32
LEARNING_RATE = 3e-5
NUM_EPOCHS = 1
WARMUP_STEPS = 100
WEIGHT_DECAY = 0.01

# 数据划分比例
TRAIN_RATIO = 0.7
VAL_RATIO = 0.15
TEST_RATIO = 0.15

# 创建必要的目录
for directory in [DATA_DIR, MODEL_DIR, RESULTS_DIR, LOGS_DIR]:
    os.makedirs(directory, exist_ok=True)
