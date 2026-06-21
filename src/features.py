"""
特征工程：滞后特征 + 滑动窗口统计。

核心约束：测试集是未来 16 天，预测第 t 天时只能用 t-16 及更早的数据。
所以所有滞后从 HORIZON(=16) 起步，滑窗也先 shift(HORIZON) 再 rolling，
保证任何一行特征都不依赖"未来"信息 —— 这是防数据泄露的关键。

特征都在 (store_nbr, family) 分组内构造，因为每个门店每个品类是一条独立的时间序列。
"""

import pandas as pd
import numpy as np
from data import HORIZON, add_calendar_features

LAGS = [16, 21, 28]                # 滞后天数（均 >= HORIZON）
ROLL_WINDOWS = [7, 14, 28]         # 滑动窗口长度
GROUP_KEYS = ["store_nbr", "family"]


def build_features(df, target_col="sales"):
    """
    输入：含 date/store_nbr/family/sales 及已合并的外部特征的长表（按时间升序）。
    输出：加好滞后、滑窗、日历特征的表。
    train/test 拼在一起调用本函数，能保证 test 的滞后特征能取到 train 末尾的真实值。
    """
    df = df.sort_values(["store_nbr", "family", "date"]).reset_index(drop=True)
    df = add_calendar_features(df)

    grp = df.groupby(GROUP_KEYS)[target_col]

    # 滞后特征：t 时刻取 t-lag 的销量
    for lag in LAGS:
        df[f"lag_{lag}"] = grp.shift(lag)

    # 滑动窗口统计：先 shift(HORIZON) 把窗口推到可用区间，再 rolling
    # 这样窗口里不会混进 t-15 ~ t 这些预测时还不知道的值
    shifted = grp.shift(HORIZON)
    for w in ROLL_WINDOWS:
        df[f"roll_mean_{w}"] = (
            shifted.groupby([df["store_nbr"], df["family"]])
            .rolling(w, min_periods=1)
            .mean()
            .reset_index(level=[0, 1], drop=True)
        )
        df[f"roll_std_{w}"] = (
            shifted.groupby([df["store_nbr"], df["family"]])
            .rolling(w, min_periods=1)
            .std()
            .reset_index(level=[0, 1], drop=True)
        )

    return df


def feature_columns(df):
    """返回送入模型的特征列名（剔除标识列与目标）。"""
    exclude = {"id", "date", "sales", "sales_log", "family", "store_nbr"}
    cat_like = ["dayofweek", "month", "year", "type", "cluster", "city", "state"]
    cols = [c for c in df.columns if c not in exclude]
    return cols, [c for c in cat_like if c in cols]


def encode_categoricals(df, cat_cols):
    """把字符串类别列转成 category dtype，LightGBM 可原生处理。"""
    for c in cat_cols:
        if df[c].dtype == object or str(df[c].dtype) == "category":
            df[c] = df[c].astype("category")
    return df
