"""
本地交叉验证：用 TimeSeriesSplit 对比 Prophet 与 LightGBM。

为什么用 TimeSeriesSplit 而不是普通 KFold？
普通 KFold 会随机打乱，导致训练集里混进比验证集更晚的日期 ——
等于"用未来预测过去"，这是时间序列里最常见的数据泄露。
TimeSeriesSplit 保证每一折的训练区间都严格早于验证区间，模拟真实预测场景。

对应简历："采用 TimeSeriesSplit 避免数据泄露，完成本地交叉验证与模型效果评估"。
"""

import warnings
import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit
import lightgbm as lgb

from data import (
    load_raw,
    prepare_oil,
    prepare_holidays,
    merge_features,
    rmsle,
)
from features import build_features, feature_columns, encode_categoricals

warnings.filterwarnings("ignore")

N_SPLITS = 3


def prepare_train_frame():
    """加载并构造带特征的训练表。"""
    raw = load_raw()
    oil = prepare_oil(raw["oil"])
    holidays = prepare_holidays(raw["holidays"])

    train = merge_features(raw["train"], oil, holidays, raw["stores"])
    train = build_features(train, target_col="sales")
    train["sales_log"] = np.log1p(train["sales"].clip(lower=0))
    # 丢掉因滞后产生的开头空值行
    train = train.dropna(subset=[c for c in train.columns if c.startswith("lag_")])
    return train


def cv_lightgbm(train):
    """LightGBM 全局模型的时间序列交叉验证。"""
    train = train.sort_values("date").reset_index(drop=True)
    feat_cols, cat_cols = feature_columns(train)
    train = encode_categoricals(train, cat_cols)

    # 按时间排序后用整数索引切分；同一天的不同门店会落在相邻 index，
    # 折边界落在某天中间的影响极小，对评估足够。
    tscv = TimeSeriesSplit(n_splits=N_SPLITS)
    X = train[feat_cols]
    y = train["sales_log"]

    scores = []
    for fold, (tr_idx, va_idx) in enumerate(tscv.split(X), 1):
        model = lgb.LGBMRegressor(
            n_estimators=600,
            learning_rate=0.05,
            num_leaves=63,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
        )
        model.fit(
            X.iloc[tr_idx],
            y.iloc[tr_idx],
            eval_set=[(X.iloc[va_idx], y.iloc[va_idx])],
            callbacks=[lgb.early_stopping(50, verbose=False)],
        )
        # 预测在 log 空间，还原回销量空间算 RMSLE
        pred = np.expm1(model.predict(X.iloc[va_idx]))
        true = train["sales"].iloc[va_idx].values
        score = rmsle(true, pred)
        scores.append(score)
        print(f"  [LightGBM] fold {fold}  RMSLE = {score:.4f}")

    print(f"  [LightGBM] mean RMSLE = {np.mean(scores):.4f}\n")
    return np.mean(scores)


def cv_prophet(train):
    """
    Prophet 传统时序基线：对销量最高的若干 (store, family) 序列各拟合一个模型，
    取平均 RMSLE 作为传统方法参照。Prophet 是单序列模型，无法吃全部特征，
    这里只演示其作为 baseline 的能力，不追求全量。
    """
    try:
        from prophet import Prophet
    except ImportError:
        print("  [Prophet] 未安装 prophet，跳过基线对比。")
        return None

    # 选销量最大的 5 条序列做示范
    top = (
        train.groupby(["store_nbr", "family"])["sales"]
        .sum()
        .sort_values(ascending=False)
        .head(5)
        .index
    )

    scores = []
    for store, family in top:
        sub = train[
            (train["store_nbr"] == store) & (train["family"] == family)
        ][["date", "sales", "is_holiday"]].sort_values("date")
        if len(sub) < 200:
            continue
        # 最后 16 天作验证，模拟竞赛预测窗口
        cutoff = sub["date"].max() - pd.Timedelta(days=16)
        tr = sub[sub["date"] <= cutoff]
        va = sub[sub["date"] > cutoff]

        m = Prophet(
            yearly_seasonality=True,
            weekly_seasonality=True,
            daily_seasonality=False,
        )
        fit_df = tr.rename(columns={"date": "ds", "sales": "y"})
        m.fit(fit_df[["ds", "y"]])

        future = va.rename(columns={"date": "ds"})[["ds"]]
        forecast = m.predict(future)
        score = rmsle(va["sales"].values, forecast["yhat"].values)
        scores.append(score)
        print(f"  [Prophet] store={store} family={family}  RMSLE = {score:.4f}")

    if scores:
        print(f"  [Prophet] mean RMSLE (top5 series) = {np.mean(scores):.4f}\n")
        return np.mean(scores)
    return None


def main():
    print("加载数据并构造特征……")
    train = prepare_train_frame()
    print(f"训练样本：{len(train):,} 行，特征已就绪。\n")

    print("=== LightGBM（全局模型，主方案）===")
    lgb_score = cv_lightgbm(train)

    print("=== Prophet（传统时序基线）===")
    prophet_score = cv_prophet(train)

    print("=== 对比小结 ===")
    print(f"LightGBM CV RMSLE: {lgb_score:.4f}")
    if prophet_score is not None:
        print(f"Prophet  CV RMSLE: {prophet_score:.4f}（仅 top5 序列，量级参考）")


if __name__ == "__main__":
    main()
