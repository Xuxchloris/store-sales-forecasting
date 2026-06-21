"""
数据加载与公共工具。

竞赛数据由多张表组成，预测目标是 train/test 中每条 (date, store_nbr, family) 的 sales。
这里把各表读进来、统一日期类型，并提供一个把外部信息（油价、节假日、门店元数据）
合并进主表的函数，供 EDA、交叉验证、训练三个脚本复用。
"""

import os
import pandas as pd
import numpy as np

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data")

# 测试集需要预测的天数（竞赛固定为未来 16 天）。
# 构造滞后/滑窗特征时，所有特征都要保证至少滞后这么多天，
# 否则预测时会引用到尚不可知的未来值 —— 这就是典型的数据泄露。
HORIZON = 16


def _read(name):
    path = os.path.join(DATA_DIR, name)
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"找不到 {path}。请到竞赛页 Data 下载并解压到 data/ 目录。"
        )
    return pd.read_csv(path)


def load_raw():
    """读取所有原始表，统一 date 为 datetime。"""
    train = _read("train.csv")
    test = _read("test.csv")
    stores = _read("stores.csv")
    oil = _read("oil.csv")
    holidays = _read("holidays_events.csv")

    for df in (train, test, oil, holidays):
        df["date"] = pd.to_datetime(df["date"])

    return {
        "train": train,
        "test": test,
        "stores": stores,
        "oil": oil,
        "holidays": holidays,
    }


def prepare_oil(oil):
    """
    油价处理：原表只有交易日有值，周末/节假日缺失。
    先按完整日历重采样，再前向填充（用最近一个已知油价代替），
    最后对开头可能仍为空的值后向填充。
    """
    oil = oil.set_index("date").sort_index()
    full_range = pd.date_range(oil.index.min(), oil.index.max(), freq="D")
    oil = oil.reindex(full_range)
    oil["dcoilwtico"] = oil["dcoilwtico"].ffill().bfill()
    oil = oil.rename_axis("date").reset_index()
    return oil


def prepare_holidays(holidays):
    """
    节假日编码：原表含 Holiday/Event/Additional 等多种类型，且有被"转移"(transferred)的假日。
    规则：transferred=True 的当天实际照常上班，不算节假日；
    真正生效的是 type==Transfer 的那天。这里产出一个按 date 去重的 is_holiday 标记。
    """
    h = holidays.copy()
    # 被转移走的原节假日当天不放假
    h = h[~((h["type"] == "Holiday") & (h["transferred"]))]
    # 只保留全国/区域级别会影响销量的类型
    effective = h[h["type"].isin(["Holiday", "Additional", "Transfer", "Bridge", "Event"])]
    flag = (
        effective[["date"]]
        .drop_duplicates()
        .assign(is_holiday=1)
    )
    return flag


def merge_features(df, oil, holidays_flag, stores):
    """把油价、节假日标记、门店元数据合并进主表。"""
    out = df.merge(oil, on="date", how="left")
    out = out.merge(holidays_flag, on="date", how="left")
    out["is_holiday"] = out["is_holiday"].fillna(0).astype(int)
    out = out.merge(stores, on="store_nbr", how="left")
    # 合并后油价仍可能有边界缺失，再兜底一次
    out["dcoilwtico"] = out["dcoilwtico"].ffill().bfill()
    return out


def add_calendar_features(df):
    """日历特征 + 傅里叶项编码周/年季节性。"""
    d = df["date"]
    df["dayofweek"] = d.dt.dayofweek
    df["day"] = d.dt.day
    df["month"] = d.dt.month
    df["year"] = d.dt.year
    df["dayofyear"] = d.dt.dayofyear
    df["is_weekend"] = (df["dayofweek"] >= 5).astype(int)
    df["is_month_start"] = d.dt.is_month_start.astype(int)
    df["is_month_end"] = d.dt.is_month_end.astype(int)
    # 厄瓜多尔公务员每月 15 号和月末发薪，销量有明显尖峰
    df["is_payday"] = ((df["day"] == 15) | d.dt.is_month_end).astype(int)

    # 傅里叶项：用连续的正余弦表示周期，比 one-hot 更平滑
    df["sin_week"] = np.sin(2 * np.pi * df["dayofweek"] / 7)
    df["cos_week"] = np.cos(2 * np.pi * df["dayofweek"] / 7)
    df["sin_year"] = np.sin(2 * np.pi * df["dayofyear"] / 365.25)
    df["cos_year"] = np.cos(2 * np.pi * df["dayofyear"] / 365.25)
    return df


def rmsle(y_true, y_pred):
    """竞赛官方指标 RMSLE（在原始销量空间计算）。"""
    y_pred = np.clip(y_pred, 0, None)
    return np.sqrt(np.mean((np.log1p(y_pred) - np.log1p(y_true)) ** 2))
