"""
主程序：虚假新闻检测实验
"""
import sys
import os

# 添加项目根目录到路径
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)

from src.data_processing import DataProcessor
from src.baseline_model import BaselineModel
from src.bert_model import BERTModel
from src.evaluation import Evaluator
from src.utils import check_gpu, print_section
import config


def main():
    """主函数"""
    print_section("虚假新闻检测实验")
    
    # 检查GPU
    use_gpu = check_gpu()
    
    # ========== 1. 数据准备 ==========
    print_section("步骤1: 数据准备")
    
    processor = DataProcessor()
    
    # 加载数据
    processor.load_data()
    
    # 数据清洗
    processor.clean_data()
    
    # 数据采样（如果数据量过大）
    processor.sample_data()
    
    # 准备内容
    processor.prepare_content()
    
    # 为基线模型准备清洗后的文本
    processor.prepare_baseline_data()
    
    # 显示数据信息
    info = processor.get_data_info()
    print("\n数据信息:")
    for key, value in info.items():
        print(f"  {key}: {value}")
    
    # 划分数据集
    train_df, val_df, test_df = processor.split_data()
    
    # ========== 2. 基线模型训练 ==========
    print_section("步骤2: 基线模型训练 (TF-IDF + SVM)")
    
    baseline_model = BaselineModel()
    
    # 训练
    baseline_model.train(
        train_df['clean_text'],
        train_df['label']
    )
    
    # 评估
    svm_metrics = baseline_model.evaluate(
        test_df['clean_text'],
        test_df['label']
    )
    
    # 保存模型
    baseline_model.save()
    
    # ========== 3. BERT模型训练 ==========
    print_section("步骤3: BERT模型微调")
    
    bert_model = BERTModel()
    
    # 准备数据集
    tokenized_train, tokenized_val, tokenized_test = bert_model.prepare_datasets(
        train_df,
        val_df,
        test_df
    )
    
    # 训练
    bert_model.train(
        tokenized_train,
        tokenized_val
    )
    
    # 评估
    bert_metrics = bert_model.evaluate(
        tokenized_test,
        test_df['label'].values
    )
    
    # 保存模型
    bert_model.save()
    
    # ========== 4. 结果评估与可视化 ==========
    print_section("步骤4: 结果评估与可视化")
    
    evaluator = Evaluator()
    
    # 获取预测结果用于可视化
    svm_predictions = svm_metrics['predictions']
    bert_predictions = bert_metrics['predictions']
    y_test = test_df['label'].values
    
    # 绘制混淆矩阵
    evaluator.plot_confusion_matrix(
        y_test, svm_predictions, 
        model_name="SVM"
    )
    evaluator.plot_confusion_matrix(
        y_test, bert_predictions,
        model_name="BERT"
    )
    
    # 模型对比
    evaluator.compare_models(svm_metrics, bert_metrics)
    
    # 生成报告
    evaluator.generate_report(svm_metrics, bert_metrics)
    
    # 错误分析
    evaluator.error_analysis(
        test_df,
        svm_predictions,
        bert_predictions,
        y_test
    )
    
    # ========== 5. 总结 ==========
    print_section("实验完成")
    
    print("\n最终结果对比:")
    print(f"{'模型':<20} {'Accuracy':<15} {'F1-Score':<15}")
    print("-" * 50)
    print(f"{'SVM (基线)':<20} {svm_metrics['accuracy']:<15.4f} {svm_metrics['f1_score']:<15.4f}")
    print(f"{'BERT (核心)':<20} {bert_metrics['accuracy']:<15.4f} {bert_metrics['f1_score']:<15.4f}")
    print("-" * 50)
    
    acc_improvement = bert_metrics['accuracy'] - svm_metrics['accuracy']
    f1_improvement = bert_metrics['f1_score'] - svm_metrics['f1_score']
    print(f"\n性能提升:")
    print(f"  Accuracy: {acc_improvement:.4f} ({acc_improvement*100:.2f}%)")
    print(f"  F1-Score: {f1_improvement:.4f} ({f1_improvement*100:.2f}%)")
    
    print(f"\n结果已保存到: {config.RESULTS_DIR}")


if __name__ == "__main__":
    main()
