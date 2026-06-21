"""
全量训练 LightGBM 并生成提交文件。

关键点：train 和 test 必须拼在一起做特征工程，
这样 test 前 16 天的滞后/滑窗特征才能取到 train 末尾的真实销量。
分开做的话 test 开头几天的滞后特征会全空。

产出 submission.csv，列为 [id, sales]，对应简历"向 Kaggle Leaderboard 提交有效预测结果"。
"""

import os
import warnings
import numpy as np
import pandas as pd
import lightgbm as lgb

from data import (
    load_raw,
    prepare_oil,
    prepare_holidays,
    merge_features,
)
from features import build_features, feature_columns, encode_categoricals

warnings.filterwarnings("ignore")

OUT_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "submission.csv")


def main():
    print("加载数据……")
    raw = load_raw()
    oil = prepare_oil(raw["oil"])
    holidays = prepare_holidays(raw["holidays"])

    train = raw["train"].copy()
    test = raw["test"].copy()
    test["sales"] = np.nan  # 占位，便于拼接后统一构造特征

    # 拼接 → 合并外部特征 → 构造时序特征
    combined = pd.concat([train, test], ignore_index=True, sort=False)
    combined = merge_features(combined, oil, holidays, raw["stores"])
    print("构造滞后 / 滑窗 / 日历特征……")
    combined = build_features(combined, target_col="sales")

    # 拆回 train / test
    is_test = combined["sales"].isna() & combined["id"].isin(test["id"])
    train_df = combined[~combined["id"].isin(test["id"])].copy()
    test_df = combined[combined["id"].isin(test["id"])].copy()

    train_df["sales_log"] = np.log1p(train_df["sales"].clip(lower=0))
    train_df = train_df.dropna(subset=[c for c in train_df.columns if c.startswith("lag_")])

    feat_cols, cat_cols = feature_columns(train_df)
    train_df = encode_categoricals(train_df, cat_cols)
    test_df = encode_categoricals(test_df, cat_cols)
    # 对齐 test 的 category 取值范围
    for c in cat_cols:
        if str(train_df[c].dtype) == "category":
            test_df[c] = pd.Categorical(test_df[c], categories=train_df[c].cat.categories)

    print(f"训练 LightGBM……（{len(train_df):,} 行，{len(feat_cols)} 个特征）")
    model = lgb.LGBMRegressor(
        n_estimators=800,
        learning_rate=0.05,
        num_leaves=63,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
    )
    model.fit(train_df[feat_cols], train_df["sales_log"])

    print("预测并生成提交文件……")
    pred_log = model.predict(test_df[feat_cols])
    pred = np.clip(np.expm1(pred_log), 0, None)  # 还原销量并截断负值

    submission = pd.DataFrame({"id": test_df["id"].values, "sales": pred})
    submission = submission.sort_values("id")
    submission.to_csv(OUT_PATH, index=False)
    print(f"已写出 {OUT_PATH}（{len(submission):,} 行）")

    # 特征重要性，面试可讲哪些特征最有用
    imp = (
        pd.Series(model.feature_importances_, index=feat_cols)
        .sort_values(ascending=False)
        .head(15)
    )
    print("\nTop 15 特征重要性：")
    print(imp.to_string())


if __name__ == "__main__":
    main()
