"""
基线模型模块：TF-IDF + SVM
"""
import pickle
import os
import sys
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
import pandas as pd

# 添加项目根目录到路径
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)
import config


class BaselineModel:
    """基线模型类：TF-IDF + SVM"""
    
    def __init__(self):
        """初始化基线模型"""
        self.vectorizer = TfidfVectorizer(
            max_features=config.TFIDF_MAX_FEATURES,
            stop_words='english',
            ngram_range=config.TFIDF_NGRAM_RANGE
        )
        self.classifier = LinearSVC(random_state=config.RANDOM_STATE)
        self.is_trained = False
    
    def train(self, X_train: pd.Series, y_train: pd.Series):
        """
        训练模型
        
        Args:
            X_train: 训练文本数据（清洗后的文本）
            y_train: 训练标签
        """
        print("开始训练基线模型 (TF-IDF + SVM)...")
        
        # TF-IDF向量化
        print("进行TF-IDF向量化...")
        X_train_vectorized = self.vectorizer.fit_transform(X_train)
        print(f"向量化完成，特征维度: {X_train_vectorized.shape[1]}")
        
        # 训练SVM
        print("训练SVM分类器...")
        self.classifier.fit(X_train_vectorized, y_train)
        self.is_trained = True
        print("基线模型训练完成")
    
    def predict(self, X_test: pd.Series) -> np.ndarray:
        """
        预测
        
        Args:
            X_test: 测试文本数据（清洗后的文本）
            
        Returns:
            预测结果
        """
        if not self.is_trained:
            raise ValueError("模型尚未训练，请先调用train()方法")
        
        X_test_vectorized = self.vectorizer.transform(X_test)
        predictions = self.classifier.predict(X_test_vectorized)
        return predictions
    
    def evaluate(self, X_test: pd.Series, y_test: pd.Series) -> dict:
        """
        评估模型
        
        Args:
            X_test: 测试文本数据
            y_test: 测试标签
            
        Returns:
            评估指标字典
        """
        predictions = self.predict(X_test)
        
        accuracy = accuracy_score(y_test, predictions)
        f1 = f1_score(y_test, predictions)
        
        metrics = {
            'accuracy': accuracy,
            'f1_score': f1,
            'predictions': predictions,
            'confusion_matrix': confusion_matrix(y_test, predictions).tolist()
        }
        
        print(f"\n基线模型评估结果:")
        print(f"Accuracy: {accuracy:.4f}")
        print(f"F1-Score: {f1:.4f}")
        print("\n分类报告:")
        print(classification_report(y_test, predictions))
        
        return metrics
    
    def save(self, model_path: str = None, vectorizer_path: str = None):
        """
        保存模型
        
        Args:
            model_path: 模型保存路径
            vectorizer_path: 向量化器保存路径
        """
        if not self.is_trained:
            raise ValueError("模型尚未训练，无法保存")
        
        model_path = model_path or config.SVM_MODEL_PATH
        vectorizer_path = vectorizer_path or config.TFIDF_VECTORIZER_PATH
        
        # 确保目录存在
        os.makedirs(os.path.dirname(model_path), exist_ok=True)
        os.makedirs(os.path.dirname(vectorizer_path), exist_ok=True)
        
        # 保存模型
        with open(model_path, 'wb') as f:
            pickle.dump(self.classifier, f)
        print(f"模型已保存到: {model_path}")
        
        # 保存向量化器
        with open(vectorizer_path, 'wb') as f:
            pickle.dump(self.vectorizer, f)
        print(f"向量化器已保存到: {vectorizer_path}")
    
    def load(self, model_path: str = None, vectorizer_path: str = None):
        """
        加载模型
        
        Args:
            model_path: 模型路径
            vectorizer_path: 向量化器路径
        """
        model_path = model_path or config.SVM_MODEL_PATH
        vectorizer_path = vectorizer_path or config.TFIDF_VECTORIZER_PATH
        
        if not os.path.exists(model_path) or not os.path.exists(vectorizer_path):
            raise FileNotFoundError(f"模型文件不存在: {model_path} 或 {vectorizer_path}")
        
        # 加载模型
        with open(model_path, 'rb') as f:
            self.classifier = pickle.load(f)
        
        # 加载向量化器
        with open(vectorizer_path, 'rb') as f:
            self.vectorizer = pickle.load(f)
        
        self.is_trained = True
        print(f"模型已从 {model_path} 加载")
