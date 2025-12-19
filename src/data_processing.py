"""
数据处理模块：数据加载、清洗和预处理
"""
import pandas as pd
import re
import numpy as np
import sys
import os
from sklearn.model_selection import train_test_split
from typing import Tuple, Optional

# 添加项目根目录到路径
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)
import config


class DataProcessor:
    """数据处理类"""
    
    def __init__(self, data_path: str = None):
        """
        初始化数据处理器
        
        Args:
            data_path: 数据文件路径，如果为None则使用config中的路径
        """
        self.data_path = data_path or config.RAW_DATA_PATH
        self.df = None
        
    def load_data(self) -> pd.DataFrame:
        """
        加载数据
        
        Returns:
            加载的DataFrame
        """
        print(f"正在加载数据: {self.data_path}")
        try:
            # 尝试读取CSV格式
            self.df = pd.read_csv(self.data_path)
        except:
            # 如果CSV失败，尝试JSON格式
            try:
                self.df = pd.read_json(self.data_path)
            except Exception as e:
                raise ValueError(f"无法读取数据文件: {e}")
        
        print(f"数据加载完成，共 {len(self.df)} 条记录")
        return self.df
    
    def clean_data(self) -> pd.DataFrame:
        """
        数据清洗：删除缺失值
        
        Returns:
            清洗后的DataFrame
        """
        if self.df is None:
            raise ValueError("请先加载数据")
        
        initial_len = len(self.df)
        # 删除缺失值
        self.df.dropna(subset=['text', 'title'], inplace=True)
        print(f"删除缺失值: {initial_len} -> {len(self.df)} 条记录")
        
        return self.df
    
    def sample_data(self, max_samples: int = None) -> pd.DataFrame:
        """
        数据采样（如果数据量过大）
        
        Args:
            max_samples: 最大样本数，如果为None则使用config中的值
            
        Returns:
            采样后的DataFrame
        """
        if self.df is None:
            raise ValueError("请先加载数据")
        
        max_samples = max_samples or config.MAX_SAMPLES
        
        if len(self.df) > max_samples:
            print(f"数据量较大 ({len(self.df)} 条)，采样到 {max_samples} 条")
            self.df = self.df.sample(
                n=max_samples, 
                random_state=config.RANDOM_STATE
            ).reset_index(drop=True)
        
        return self.df
    
    def prepare_content(self) -> pd.DataFrame:
        """
        准备文本内容：合并标题和正文
        
        Returns:
            处理后的DataFrame
        """
        if self.df is None:
            raise ValueError("请先加载数据")
        
        # 合并标题和正文
        self.df['content'] = self.df['title'] + " " + self.df['text']
        print("已合并标题和正文")
        
        return self.df
    
    def clean_text_for_baseline(self, text: str) -> str:
        """
        为基线模型清洗文本（去除URL、转小写）
        
        Args:
            text: 原始文本
            
        Returns:
            清洗后的文本
        """
        if pd.isna(text):
            return ""
        text = str(text)
        text = re.sub(r'http\S+', '', text)  # 去除URL
        text = text.lower()  # 转小写
        return text
    
    def prepare_baseline_data(self) -> pd.DataFrame:
        """
        为基线模型准备数据（清洗文本）
        
        Returns:
            处理后的DataFrame
        """
        if self.df is None:
            raise ValueError("请先加载数据")
        
        if 'content' not in self.df.columns:
            self.prepare_content()
        
        # 为基线模型清洗文本
        self.df['clean_text'] = self.df['content'].apply(self.clean_text_for_baseline)
        print("已为基线模型准备清洗后的文本")
        
        return self.df
    
    def split_data(
        self, 
        test_size: float = None,
        val_size: float = None
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        划分数据集
        
        Args:
            test_size: 测试集比例，如果为None则使用config中的值
            val_size: 验证集比例，如果为None则使用config中的值
            
        Returns:
            (训练集, 验证集, 测试集) 或 (训练集, 测试集)
        """
        if self.df is None:
            raise ValueError("请先加载数据")
        
        # 获取标签列（假设标签列名为'label'）
        if 'label' not in self.df.columns:
            # 尝试其他可能的标签列名
            possible_labels = ['Label', 'labels', 'is_fake', 'fake']
            label_col = None
            for col in possible_labels:
                if col in self.df.columns:
                    label_col = col
                    break
            
            if label_col is None:
                raise ValueError("未找到标签列，请确保数据中包含'label'列")
            else:
                self.df['label'] = self.df[label_col]
        
        # 准备特征和标签
        X = self.df[['content', 'clean_text']] if 'clean_text' in self.df.columns else self.df[['content']]
        y = self.df['label']
        
        # 划分训练集和测试集
        test_size = test_size or config.TEST_RATIO
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, 
            test_size=test_size, 
            random_state=config.RANDOM_STATE,
            stratify=y
        )
        
        # 如果需要验证集
        if val_size or config.VAL_RATIO > 0:
            val_size = val_size or config.VAL_RATIO
            X_train, X_val, y_train, y_val = train_test_split(
                X_train, y_train,
                test_size=val_size / (1 - test_size),
                random_state=config.RANDOM_STATE,
                stratify=y_train
            )
            
            train_df = pd.DataFrame({
                'content': X_train['content'].values,
                'label': y_train.values
            })
            if 'clean_text' in X_train.columns:
                train_df['clean_text'] = X_train['clean_text'].values
            
            val_df = pd.DataFrame({
                'content': X_val['content'].values,
                'label': y_val.values
            })
            if 'clean_text' in X_val.columns:
                val_df['clean_text'] = X_val['clean_text'].values
            
            test_df = pd.DataFrame({
                'content': X_test['content'].values,
                'label': y_test.values
            })
            if 'clean_text' in X_test.columns:
                test_df['clean_text'] = X_test['clean_text'].values
            
            print(f"数据划分完成: 训练集 {len(train_df)}, 验证集 {len(val_df)}, 测试集 {len(test_df)}")
            return train_df, val_df, test_df
        else:
            train_df = pd.DataFrame({
                'content': X_train['content'].values,
                'label': y_train.values
            })
            if 'clean_text' in X_train.columns:
                train_df['clean_text'] = X_train['clean_text'].values
            
            test_df = pd.DataFrame({
                'content': X_test['content'].values,
                'label': y_test.values
            })
            if 'clean_text' in X_test.columns:
                test_df['clean_text'] = X_test['clean_text'].values
            
            print(f"数据划分完成: 训练集 {len(train_df)}, 测试集 {len(test_df)}")
            return train_df, test_df
    
    def get_data_info(self) -> dict:
        """
        获取数据基本信息
        
        Returns:
            包含数据信息的字典
        """
        if self.df is None:
            raise ValueError("请先加载数据")
        
        info = {
            'total_samples': len(self.df),
            'columns': list(self.df.columns),
        }
        
        if 'label' in self.df.columns:
            info['label_distribution'] = self.df['label'].value_counts().to_dict()
            info['label_balance'] = len(self.df[self.df['label'] == 0]) / len(self.df[self.df['label'] == 1])
        
        if 'content' in self.df.columns:
            text_lengths = self.df['content'].str.len()
            info['avg_text_length'] = text_lengths.mean()
            info['max_text_length'] = text_lengths.max()
            info['min_text_length'] = text_lengths.min()
        
        return info
