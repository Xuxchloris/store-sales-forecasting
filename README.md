# Store Sales – Time Series Forecasting

Kaggle 竞赛方案：[Store Sales - Time Series Forecasting](https://www.kaggle.com/competitions/store-sales-time-series-forecasting)

预测厄瓜多尔 Favorita 连锁超市各门店、各商品大类（family）每日销量（`unit_sales`）。

## 成绩

- 本地 3 折 TimeSeriesSplit CV：LightGBM mean RMSLE ≈ **0.705**
- Kaggle Leaderboard（Late Submission）：**RMSLE 0.569**

> 说明：Prophet 仅对销量 top5 序列拟合作为传统时序基线（单序列模型，不具规模化能力），
> LightGBM 为覆盖全部 1782 条序列的全局主方案。两者评估范围不同，不能直接横向比较分数。

## 数据准备

到竞赛页 `Data` 下载并解压到 `data/` 目录：

```
data/
  train.csv
  test.csv
  stores.csv
  oil.csv
  holidays_events.csv
  transactions.csv      # 本方案未用到，可选
  sample_submission.csv
```

## 运行

```bash
pip install -r requirements.txt

# 1. EDA：缺失值 / 季节性 / 趋势可视化（产出 figures/）
python src/eda.py

# 2. 本地交叉验证：TimeSeriesSplit 对比 Prophet vs LightGBM
python src/cross_validate.py

# 3. 全量训练 LightGBM 并生成提交文件 submission.csv
python src/train_predict.py
```

### 在 Kaggle Notebook 上运行

`kaggle_notebook.py` 是合并好的单文件版本：竞赛页 → `Code` → New Notebook，整段粘贴后 Run All 即可，数据由 Kaggle 自动挂载（路径见文件内 `DATA_DIR`）。

## 方案说明

- **缺失值与季节性**：油价 `dcoilwtico` 前向填充补缺；销量目标用 `log1p` 压缩量级并稳定方差；周/月/年周期通过日历特征 + 傅里叶项编码。
- **特征工程**：分组（store × family）滞后特征（lag 16/21/28）、滑动窗口统计（mean/std，window 7/14/28）、节假日编码、油价、`onpromotion`、日历特征。
- **多步预测**：测试集为未来 16 天，滞后特征统一以"距训练末尾 ≥16 天"的窗口构造，避免预测时引用到未知未来值。这也是分数偏保守的代价——放弃了近 7 天的强信号，换取严格无泄露。
- **验证**：`TimeSeriesSplit` 按时间顺序切分，训练折永远早于验证折，杜绝用未来数据预测过去（数据泄露）。评估指标 RMSLE（竞赛官方指标）。
- **模型对比**：Prophet（单序列加法模型，捕捉趋势+季节+节假日）作为传统时序基线；LightGBM（全局模型，吃全部特征）为主方案。

## 评估指标

竞赛使用 RMSLE。因目标已做 `log1p`，在 log 空间用 RMSE 等价于原空间的 RMSLE。
