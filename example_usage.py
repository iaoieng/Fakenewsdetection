"""
示例使用脚本：展示如何使用各个模块
"""
import sys
import os

# 添加src目录到路径
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from src.data_processing import DataProcessor
from src.baseline_model import BaselineModel
from src.bert_model import BERTModel
from src.evaluation import Evaluator
import config


def example_data_processing():
    """示例：数据处理"""
    print("=" * 60)
    print("示例1: 数据处理")
    print("=" * 60)
    
    processor = DataProcessor()
    processor.load_data()
    processor.clean_data()
    processor.sample_data()
    processor.prepare_content()
    processor.prepare_baseline_data()
    
    # 获取数据信息
    info = processor.get_data_info()
    print("\n数据信息:")
    for key, value in info.items():
        print(f"  {key}: {value}")
    
    # 划分数据
    train_df, val_df, test_df = processor.split_data()
    print(f"\n数据划分: 训练集 {len(train_df)}, 验证集 {len(val_df)}, 测试集 {len(test_df)}")
    
    return train_df, val_df, test_df


def example_baseline_model(train_df, test_df):
    """示例：基线模型"""
    print("\n" + "=" * 60)
    print("示例2: 基线模型训练")
    print("=" * 60)
    
    model = BaselineModel()
    
    # 训练
    model.train(train_df['clean_text'], train_df['label'])
    
    # 评估
    metrics = model.evaluate(test_df['clean_text'], test_df['label'])
    
    # 保存
    model.save()
    
    return metrics


def example_bert_model(train_df, val_df, test_df):
    """示例：BERT模型"""
    print("\n" + "=" * 60)
    print("示例3: BERT模型训练")
    print("=" * 60)
    
    model = BERTModel()
    
    # 准备数据集
    tokenized_train, tokenized_val, tokenized_test = model.prepare_datasets(
        train_df, val_df, test_df
    )
    
    # 训练
    model.train(tokenized_train, tokenized_val)
    
    # 评估
    metrics = model.evaluate(tokenized_test, test_df['label'].values)
    
    # 保存
    model.save()
    
    return metrics


def example_evaluation(svm_metrics, bert_metrics, test_df, svm_pred, bert_pred):
    """示例：评估和可视化"""
    print("\n" + "=" * 60)
    print("示例4: 结果评估")
    print("=" * 60)
    
    evaluator = Evaluator()
    
    # 绘制混淆矩阵
    evaluator.plot_confusion_matrix(
        test_df['label'].values, svm_pred, "SVM"
    )
    evaluator.plot_confusion_matrix(
        test_df['label'].values, bert_pred, "BERT"
    )
    
    # 模型对比
    evaluator.compare_models(svm_metrics, bert_metrics)
    
    # 生成报告
    evaluator.generate_report(svm_metrics, bert_metrics)
    
    # 错误分析
    evaluator.error_analysis(
        test_df, svm_pred, bert_pred, test_df['label'].values
    )


if __name__ == "__main__":
    print("虚假新闻检测 - 模块使用示例\n")
    
    # 注意：运行此示例需要先准备数据文件
    print("注意：运行此示例需要先准备数据文件到 data/ 目录\n")
    
    # 示例：完整流程
    # train_df, val_df, test_df = example_data_processing()
    # svm_metrics = example_baseline_model(train_df, test_df)
    # bert_metrics = example_bert_model(train_df, val_df, test_df)
    # example_evaluation(
    #     svm_metrics, bert_metrics, test_df,
    #     svm_metrics['predictions'], bert_metrics['predictions']
    # )
    
    print("请运行 main.py 执行完整实验")
