"""
BERT模型模块：BERT微调
"""
import os
import sys
import numpy as np
import torch
from transformers import (
    BertForSequenceClassification,
    AutoTokenizer,
    TrainingArguments,
    Trainer
)
from datasets import Dataset
from sklearn.metrics import accuracy_score, f1_score
import pandas as pd

# 添加项目根目录到路径
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)
import config


class BERTModel:
    """BERT模型类"""
    
    def __init__(self, model_name: str = None):
        """
        初始化BERT模型
        
        Args:
            model_name: 预训练模型名称，如果为None则使用config中的值
        """
        self.model_name = model_name or config.BERT_MODEL_NAME
        self.tokenizer = None
        self.model = None
        self.trainer = None
        self.is_trained = False
        
        print(f"初始化BERT模型: {self.model_name}")
        self._load_model()
    
    def _load_model(self):
        """加载预训练模型和tokenizer"""
        print("加载预训练BERT模型和Tokenizer...")
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self.model = BertForSequenceClassification.from_pretrained(
            self.model_name,
            num_labels=2
        )
        print("模型加载完成")
    
    def _tokenize_data(self, texts: pd.Series) -> Dataset:
        """
        对文本进行tokenization
        
        Args:
            texts: 文本序列
            
        Returns:
            tokenized数据集
        """
        def tokenize_function(examples):
            return self.tokenizer(
                examples['text'],
                truncation=True,
                padding='max_length',
                max_length=config.MAX_LENGTH
            )
        
        dataset = Dataset.from_pandas(pd.DataFrame({'text': texts}))
        tokenized = dataset.map(tokenize_function, batched=True)
        return tokenized
    
    def prepare_datasets(
        self, 
        train_df: pd.DataFrame,
        val_df: pd.DataFrame = None,
        test_df: pd.DataFrame = None
    ) -> tuple:
        """
        准备训练、验证和测试数据集
        
        Args:
            train_df: 训练数据DataFrame，需包含'content'和'label'列
            val_df: 验证数据DataFrame（可选）
            test_df: 测试数据DataFrame（可选）
            
        Returns:
            (tokenized_train, tokenized_val, tokenized_test) 或 (tokenized_train, tokenized_test)
        """
        print("准备BERT数据集...")
        
        # Tokenize训练集
        train_texts = train_df['content']
        train_labels = train_df['label']
        tokenized_train = self._tokenize_data(train_texts)
        tokenized_train = tokenized_train.add_column('labels', train_labels.values)
        
        results = [tokenized_train]
        
        # Tokenize验证集（如果有）
        if val_df is not None:
            val_texts = val_df['content']
            val_labels = val_df['label']
            tokenized_val = self._tokenize_data(val_texts)
            tokenized_val = tokenized_val.add_column('labels', val_labels.values)
            results.append(tokenized_val)
        else:
            results.append(None)
        
        # Tokenize测试集（如果有）
        if test_df is not None:
            test_texts = test_df['content']
            test_labels = test_df['label']
            tokenized_test = self._tokenize_data(test_texts)
            tokenized_test = tokenized_test.add_column('labels', test_labels.values)
            results.append(tokenized_test)
        else:
            results.append(None)
        
        print("数据集准备完成")
        return tuple(results)
    
    def _compute_metrics(self, eval_pred):
        """计算评估指标"""
        predictions, labels = eval_pred
        predictions = np.argmax(predictions, axis=1)
        return {
            'accuracy': accuracy_score(labels, predictions),
            'f1': f1_score(labels, predictions)
        }
    
    def train(
        self,
        train_dataset: Dataset,
        val_dataset: Dataset = None,
        output_dir: str = None
    ):
        """
        训练BERT模型
        
        Args:
            train_dataset: 训练数据集
            val_dataset: 验证数据集（可选）
            output_dir: 模型输出目录
        """
        print("开始训练BERT模型...")
        
        output_dir = output_dir or config.BERT_MODEL_PATH
        
        # 检查是否有GPU
        use_gpu = torch.cuda.is_available()
        
        # 训练参数
        training_args = TrainingArguments(
            output_dir=output_dir,
            num_train_epochs=config.NUM_EPOCHS,
            per_device_train_batch_size=config.BATCH_SIZE,
            per_device_eval_batch_size=config.BATCH_SIZE,
            warmup_steps=config.WARMUP_STEPS,
            weight_decay=config.WEIGHT_DECAY,
            logging_dir=config.LOGS_DIR,
            eval_strategy="no" if val_dataset is None else "epoch",  # 新版本使用 eval_strategy
            save_strategy="no",
            learning_rate=config.LEARNING_RATE,
            fp16=use_gpu,  # 如果GPU可用则使用混合精度
            dataloader_pin_memory=use_gpu,  # 只在有GPU时启用pin_memory
            report_to="none",
            load_best_model_at_end=False
        )
        
        # 创建Trainer
        self.trainer = Trainer(
            model=self.model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=val_dataset,
            compute_metrics=self._compute_metrics if val_dataset is not None else None
        )
        
        # 训练
        self.trainer.train()
        self.is_trained = True
        print("BERT模型训练完成")
    
    def predict(self, test_dataset: Dataset) -> np.ndarray:
        """
        预测
        
        Args:
            test_dataset: 测试数据集
            
        Returns:
            预测结果
        """
        if not self.is_trained:
            raise ValueError("模型尚未训练，请先调用train()方法")
        
        if self.trainer is None:
            # 如果没有trainer，创建一个用于预测
            use_gpu = torch.cuda.is_available()
            training_args = TrainingArguments(
                output_dir=config.BERT_MODEL_PATH,
                per_device_eval_batch_size=config.BATCH_SIZE,
                dataloader_pin_memory=use_gpu,  # 只在有GPU时启用pin_memory
                report_to="none"
            )
            self.trainer = Trainer(
                model=self.model,
                args=training_args
            )
        
        predictions = self.trainer.predict(test_dataset)
        return np.argmax(predictions.predictions, axis=1)
    
    def evaluate(self, test_dataset: Dataset, y_test: np.ndarray) -> dict:
        """
        评估模型
        
        Args:
            test_dataset: 测试数据集
            y_test: 真实标签
            
        Returns:
            评估指标字典
        """
        predictions = self.predict(test_dataset)
        
        accuracy = accuracy_score(y_test, predictions)
        f1 = f1_score(y_test, predictions)
        
        metrics = {
            'accuracy': accuracy,
            'f1_score': f1,
            'predictions': predictions
        }
        
        print(f"\nBERT模型评估结果:")
        print(f"Accuracy: {accuracy:.4f}")
        print(f"F1-Score: {f1:.4f}")
        
        return metrics
    
    def save(self, output_dir: str = None):
        """
        保存模型
        
        Args:
            output_dir: 保存目录
        """
        if not self.is_trained:
            raise ValueError("模型尚未训练，无法保存")
        
        output_dir = output_dir or config.BERT_MODEL_PATH
        os.makedirs(output_dir, exist_ok=True)
        
        self.model.save_pretrained(output_dir)
        self.tokenizer.save_pretrained(output_dir)
        print(f"BERT模型已保存到: {output_dir}")
    
    def load(self, model_dir: str = None):
        """
        加载模型
        
        Args:
            model_dir: 模型目录
        """
        model_dir = model_dir or config.BERT_MODEL_PATH
        
        if not os.path.exists(model_dir):
            raise FileNotFoundError(f"模型目录不存在: {model_dir}")
        
        print(f"从 {model_dir} 加载BERT模型...")
        self.model = BertForSequenceClassification.from_pretrained(model_dir)
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir)
        self.is_trained = True
        print("模型加载完成")
