"""
评估模块：模型评估和可视化
"""
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import sys
from sklearn.metrics import confusion_matrix, classification_report
import pandas as pd
import os

# 添加项目根目录到路径
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)
import config

# 设置中文字体（如果需要显示中文）
plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


class Evaluator:
    """评估器类"""
    
    def __init__(self, results_dir: str = None):
        """
        初始化评估器
        
        Args:
            results_dir: 结果保存目录
        """
        self.results_dir = results_dir or config.RESULTS_DIR
        os.makedirs(self.results_dir, exist_ok=True)
    
    def plot_confusion_matrix(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        model_name: str = "Model",
        save_path: str = None
    ):
        """
        绘制混淆矩阵
        
        Args:
            y_true: 真实标签
            y_pred: 预测标签
            model_name: 模型名称
            save_path: 保存路径
        """
        cm = confusion_matrix(y_true, y_pred)
        
        plt.figure(figsize=(8, 6))
        sns.heatmap(
            cm, 
            annot=True, 
            fmt='d', 
            cmap='Blues',
            xticklabels=['真实新闻', '虚假新闻'],
            yticklabels=['真实新闻', '虚假新闻']
        )
        plt.title(f'{model_name} 混淆矩阵')
        plt.ylabel('真实标签')
        plt.xlabel('预测标签')
        
        if save_path is None:
            save_path = os.path.join(self.results_dir, f'{model_name}_confusion_matrix.png')
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"混淆矩阵已保存到: {save_path}")
        plt.close()
    
    def compare_models(
        self,
        svm_metrics: dict,
        bert_metrics: dict,
        save_path: str = None
    ):
        """
        对比两个模型的性能
        
        Args:
            svm_metrics: SVM模型指标字典
            bert_metrics: BERT模型指标字典
            save_path: 保存路径
        """
        models = ['SVM (基线)', 'BERT (核心)']
        accuracies = [svm_metrics['accuracy'], bert_metrics['accuracy']]
        f1_scores = [svm_metrics['f1_score'], bert_metrics['f1_score']]
        
        x = np.arange(len(models))
        width = 0.35
        
        fig, ax = plt.subplots(figsize=(10, 6))
        bars1 = ax.bar(x - width/2, accuracies, width, label='Accuracy', alpha=0.8)
        bars2 = ax.bar(x + width/2, f1_scores, width, label='F1-Score', alpha=0.8)
        
        ax.set_ylabel('分数')
        ax.set_title('模型性能对比')
        ax.set_xticks(x)
        ax.set_xticklabels(models)
        ax.legend()
        ax.set_ylim([0, 1])
        
        # 添加数值标签
        for bars in [bars1, bars2]:
            for bar in bars:
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height,
                       f'{height:.3f}',
                       ha='center', va='bottom')
        
        plt.tight_layout()
        
        if save_path is None:
            save_path = os.path.join(self.results_dir, 'model_comparison.png')
        
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"模型对比图已保存到: {save_path}")
        plt.close()
    
    def generate_report(
        self,
        svm_metrics: dict,
        bert_metrics: dict,
        save_path: str = None
    ):
        """
        生成评估报告
        
        Args:
            svm_metrics: SVM模型指标
            bert_metrics: BERT模型指标
            save_path: 保存路径
        """
        if save_path is None:
            save_path = os.path.join(self.results_dir, 'evaluation_report.txt')
        
        with open(save_path, 'w', encoding='utf-8') as f:
            f.write("=" * 60 + "\n")
            f.write("虚假新闻检测模型评估报告\n")
            f.write("=" * 60 + "\n\n")
            
            f.write("1. 基线模型 (SVM + TF-IDF)\n")
            f.write("-" * 60 + "\n")
            f.write(f"Accuracy: {svm_metrics['accuracy']:.4f}\n")
            f.write(f"F1-Score: {svm_metrics['f1_score']:.4f}\n\n")
            
            f.write("2. 核心模型 (BERT)\n")
            f.write("-" * 60 + "\n")
            f.write(f"Accuracy: {bert_metrics['accuracy']:.4f}\n")
            f.write(f"F1-Score: {bert_metrics['f1_score']:.4f}\n\n")
            
            f.write("3. 性能提升\n")
            f.write("-" * 60 + "\n")
            acc_improvement = bert_metrics['accuracy'] - svm_metrics['accuracy']
            f1_improvement = bert_metrics['f1_score'] - svm_metrics['f1_score']
            f.write(f"Accuracy提升: {acc_improvement:.4f} ({acc_improvement*100:.2f}%)\n")
            f.write(f"F1-Score提升: {f1_improvement:.4f} ({f1_improvement*100:.2f}%)\n")
        
        print(f"评估报告已保存到: {save_path}")
    
    def error_analysis(
        self,
        test_df: pd.DataFrame,
        svm_predictions: np.ndarray,
        bert_predictions: np.ndarray,
        y_true: np.ndarray,
        num_samples: int = 5
    ):
        """
        错误分析：找出SVM分错但BERT分对的样本
        
        Args:
            test_df: 测试数据DataFrame
            svm_predictions: SVM预测结果
            bert_predictions: BERT预测结果
            y_true: 真实标签
            num_samples: 分析的样本数量
        """
        # 找出SVM分错但BERT分对的样本
        svm_wrong = (svm_predictions != y_true)
        bert_correct = (bert_predictions == y_true)
        interesting_samples = svm_wrong & bert_correct
        
        if interesting_samples.sum() == 0:
            print("未找到SVM分错但BERT分对的样本")
            return
        
        # 随机选择几个样本
        indices = np.where(interesting_samples)[0]
        if len(indices) > num_samples:
            indices = np.random.choice(indices, num_samples, replace=False)
        
        print(f"\n错误分析：SVM分错但BERT分对的样本 (共 {len(indices)} 个):")
        print("=" * 80)
        
        for idx in indices:
            print(f"\n样本 {idx}:")
            print(f"真实标签: {'虚假新闻' if y_true[idx] == 1 else '真实新闻'}")
            print(f"SVM预测: {'虚假新闻' if svm_predictions[idx] == 1 else '真实新闻'}")
            print(f"BERT预测: {'虚假新闻' if bert_predictions[idx] == 1 else '真实新闻'}")
            content = test_df.iloc[idx]['content']
            # 只显示前200个字符
            if len(content) > 200:
                print(f"内容预览: {content[:200]}...")
            else:
                print(f"内容: {content}")
            print("-" * 80)
