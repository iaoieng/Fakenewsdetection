# 数据目录说明

## 数据文件要求

请将 FakeNewsNet 数据集放置在此目录下。

### 数据格式

数据文件应为 CSV 格式，包含以下列：

- `title`: 新闻标题
- `text`: 新闻正文
- `label`: 标签（0=真实新闻，1=虚假新闻）

### 数据获取

可以从以下来源获取 FakeNewsNet 数据集：

1. **GitHub 仓库**: https://github.com/KaiDMML/FakeNewsNet
2. **预处理版本**: 推荐使用已处理好的 CSV 格式数据

### 数据文件命名

默认数据文件名为 `fakenewsnet_dataset.csv`，如果使用其他文件名，请在 `config.py` 中修改 `RAW_DATA_PATH`。

### 示例数据格式

```csv
title,text,label
"Breaking News: ...","This is the article content...",0
"Shocking Discovery: ...","Another article content...",1
```
