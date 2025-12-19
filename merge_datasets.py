"""
数据合并脚本：将多个CSV文件合并为统一格式的数据集
"""
import pandas as pd
import os
import config

def merge_datasets():
    """
    合并多个数据集文件
    """
    data_dir = config.DATA_DIR
    
    # 定义文件路径和对应的标签
    files_config = [
        {'path': os.path.join(data_dir, 'gossipcop_fake.csv'), 'label': 1, 'source': 'gossipcop'},
        {'path': os.path.join(data_dir, 'gossipcop_real.csv'), 'label': 0, 'source': 'gossipcop'},
        {'path': os.path.join(data_dir, 'politifact_fake.csv'), 'label': 1, 'source': 'politifact'},
        {'path': os.path.join(data_dir, 'politifact_real.csv'), 'label': 0, 'source': 'politifact'},
    ]
    
    all_data = []
    
    print("开始合并数据集...")
    
    for file_config in files_config:
        file_path = file_config['path']
        label = file_config['label']
        source = file_config['source']
        
        if not os.path.exists(file_path):
            print(f"警告: 文件不存在，跳过: {file_path}")
            continue
        
        print(f"正在处理: {os.path.basename(file_path)} (标签={label})")
        
        try:
            df = pd.read_csv(file_path)
            print(f"  读取了 {len(df)} 条记录")
            
            # 检查必要的列是否存在
            if 'title' not in df.columns:
                print(f"  警告: 文件 {file_path} 缺少 'title' 列，跳过")
                continue
            
            # 创建新的DataFrame，包含所需的列
            merged_df = pd.DataFrame()
            merged_df['title'] = df['title']
            
            # 如果有text列，使用它；否则使用title作为text
            if 'text' in df.columns:
                merged_df['text'] = df['text']
            else:
                # 如果没有text列，使用title作为text（或者设置为空字符串）
                print(f"  注意: 文件缺少 'text' 列，将使用 'title' 作为文本内容")
                merged_df['text'] = df['title']
            
            # 添加标签
            merged_df['label'] = label
            
            # 添加数据源信息（可选，用于分析）
            merged_df['source'] = source
            
            # 删除缺失值
            initial_len = len(merged_df)
            merged_df = merged_df.dropna(subset=['title', 'text'])
            if len(merged_df) < initial_len:
                print(f"  删除了 {initial_len - len(merged_df)} 条包含缺失值的记录")
            
            all_data.append(merged_df)
            print(f"  处理完成: {len(merged_df)} 条有效记录")
            
        except Exception as e:
            print(f"  错误: 处理文件 {file_path} 时出错: {e}")
            continue
    
    if not all_data:
        raise ValueError("没有成功加载任何数据文件！")
    
    # 合并所有数据
    final_df = pd.concat(all_data, ignore_index=True)
    
    print(f"\n合并完成！")
    print(f"总记录数: {len(final_df)}")
    print(f"标签分布:")
    print(final_df['label'].value_counts().to_string())
    print(f"\n数据源分布:")
    print(final_df['source'].value_counts().to_string())
    
    # 保存合并后的数据
    output_path = config.RAW_DATA_PATH
    final_df.to_csv(output_path, index=False, encoding='utf-8')
    print(f"\n合并后的数据已保存到: {output_path}")
    
    return final_df

if __name__ == "__main__":
    merge_datasets()

