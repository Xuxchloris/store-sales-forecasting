# %% [markdown]
# # Store Sales – Time Series Forecasting
#
# 厄瓜多尔 Favorita 连锁超市销量预测。单文件 Kaggle Notebook 版本。
#
# 方案：LightGBM 全局模型（主） + Prophet 传统时序基线（对比），
# 滞后/滑窗/日历特征 + TimeSeriesSplit 交叉验证避免数据泄露。
#
# **用法**：New Notebook 后整段粘贴，从上到下 Run All。
# 数据由 Kaggle 自动挂载到 /kaggle/input/，无需上传 csv。

# %% [code]
import os
import warnings
import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit
import lightgbm as lgb

warnings.filterwarnings("ignore")

# Kaggle 竞赛数据自动挂载在此路径；本地跑改成 "data" 即可
DATA_DIR = "/kaggle/input/store-sales-time-series-forecasting"

# 测试集为未来 16 天。所有滞后/滑窗特征都要滞后 >=16 天，
# 否则预测时会引用尚不可知的未来值 —— 这是典型数据泄露。
HORIZON = 16
LAGS = [16, 21, 28]
ROLL_WINDOWS = [7, 14, 28]
GROUP_KEYS = ["store_nbr", "family"]


# %% [markdown]
# ## 1. 数据加载与缺失值处理

# %% [code]
def load_raw():
    train = pd.read_csv(os.path.join(DATA_DIR, "train.csv"))
    test = pd.read_csv(os.path.join(DATA_DIR, "test.csv"))
    stores = pd.read_csv(os.path.join(DATA_DIR, "stores.csv"))
    oil = pd.read_csv(os.path.join(DATA_DIR, "oil.csv"))
    holidays = pd.read_csv(os.path.join(DATA_DIR, "holidays_events.csv"))
    for df in (train, test, oil, holidays):
        df["date"] = pd.to_datetime(df["date"])
    return {"train": train, "test": test, "stores": stores,
            "oil": oil, "holidays": holidays}


def prepare_oil(oil):
    """油价只在交易日有值，按完整日历重采样后前向填充补缺。"""
    oil = oil.set_index("date").sort_index()
    full = pd.date_range(oil.index.min(), oil.index.max(), freq="D")
    oil = oil.reindex(full)
    oil["dcoilwtico"] = oil["dcoilwtico"].ffill().bfill()
    return oil.rename_axis("date").reset_index()


def prepare_holidays(holidays):
    """节假日编码：被转移走(transferred)的假日当天照常上班，不算节假日。"""
    h = holidays.copy()
    h = h[~((h["type"] == "Holiday") & (h["transferred"]))]
    eff = h[h["type"].isin(["Holiday", "Additional", "Transfer", "Bridge", "Event"])]
    return eff[["date"]].drop_duplicates().assign(is_holiday=1)


def merge_features(df, oil, holidays_flag, stores):
    out = df.merge(oil, on="date", how="left")
    out = out.merge(holidays_flag, on="date", how="left")
    out["is_holiday"] = out["is_holiday"].fillna(0).astype(int)
    out = out.merge(stores, on="store_nbr", how="left")
    out["dcoilwtico"] = out["dcoilwtico"].ffill().bfill()
    return out


def rmsle(y_true, y_pred):
    """竞赛官方指标 RMSLE（原始销量空间）。"""
    y_pred = np.clip(y_pred, 0, None)
    return np.sqrt(np.mean((np.log1p(y_pred) - np.log1p(y_true)) ** 2))


# %% [markdown]
# ## 2. 特征工程：滞后 + 滑窗 + 日历

# %% [code]
def add_calendar_features(df):
    d = df["date"]
    df["dayofweek"] = d.dt.dayofweek
    df["day"] = d.dt.day
    df["month"] = d.dt.month
    df["year"] = d.dt.year
    df["dayofyear"] = d.dt.dayofyear
    df["is_weekend"] = (df["dayofweek"] >= 5).astype(int)
    df["is_month_start"] = d.dt.is_month_start.astype(int)
    df["is_month_end"] = d.dt.is_month_end.astype(int)
    # 厄瓜多尔公务员 15 号与月末发薪，销量有尖峰
    df["is_payday"] = ((df["day"] == 15) | d.dt.is_month_end).astype(int)
    # 傅里叶项编码周期性，比 one-hot 更平滑
    df["sin_week"] = np.sin(2 * np.pi * df["dayofweek"] / 7)
    df["cos_week"] = np.cos(2 * np.pi * df["dayofweek"] / 7)
    df["sin_year"] = np.sin(2 * np.pi * df["dayofyear"] / 365.25)
    df["cos_year"] = np.cos(2 * np.pi * df["dayofyear"] / 365.25)
    return df


def build_features(df, target_col="sales"):
    df = df.sort_values(["store_nbr", "family", "date"]).reset_index(drop=True)
    df = add_calendar_features(df)
    grp = df.groupby(GROUP_KEYS)[target_col]

    # 滞后特征
    for lag in LAGS:
        df[f"lag_{lag}"] = grp.shift(lag)

    # 滑窗：先 shift(HORIZON) 推到可用区间再 rolling，窗口不混入未来
    shifted = grp.shift(HORIZON)
    for w in ROLL_WINDOWS:
        roll = shifted.groupby([df["store_nbr"], df["family"]]).rolling(w, min_periods=1)
        df[f"roll_mean_{w}"] = roll.mean().reset_index(level=[0, 1], drop=True)
        df[f"roll_std_{w}"] = roll.std().reset_index(level=[0, 1], drop=True)
    return df


def feature_columns(df):
    exclude = {"id", "date", "sales", "sales_log", "family", "store_nbr"}
    cat_like = ["dayofweek", "month", "year", "type", "cluster", "city", "state"]
    cols = [c for c in df.columns if c not in exclude]
    return cols, [c for c in cat_like if c in cols]


def encode_categoricals(df, cat_cols):
    for c in cat_cols:
        if df[c].dtype == object or str(df[c].dtype) == "category":
            df[c] = df[c].astype("category")
    return df


# %% [markdown]
# ## 3. 本地交叉验证：TimeSeriesSplit
#
# 普通 KFold 随机打乱会让训练集混进比验证集更晚的日期（用未来预测过去 = 数据泄露）。
# TimeSeriesSplit 保证训练折永远早于验证折，模拟真实预测场景。

# %% [code]
def prepare_train_frame():
    raw = load_raw()
    oil = prepare_oil(raw["oil"])
    holidays = prepare_holidays(raw["holidays"])
    train = merge_features(raw["train"], oil, holidays, raw["stores"])
    train = build_features(train, "sales")
    train["sales_log"] = np.log1p(train["sales"].clip(lower=0))
    train = train.dropna(subset=[c for c in train.columns if c.startswith("lag_")])
    return train


def cv_lightgbm(train, n_splits=3):
    train = train.sort_values("date").reset_index(drop=True)
    feat_cols, cat_cols = feature_columns(train)
    train = encode_categoricals(train, cat_cols)
    X, y = train[feat_cols], train["sales_log"]

    tscv = TimeSeriesSplit(n_splits=n_splits)
    scores = []
    for fold, (tr, va) in enumerate(tscv.split(X), 1):
        model = lgb.LGBMRegressor(
            n_estimators=600, learning_rate=0.05, num_leaves=63,
            subsample=0.8, colsample_bytree=0.8, random_state=42)
        model.fit(X.iloc[tr], y.iloc[tr],
                  eval_set=[(X.iloc[va], y.iloc[va])],
                  callbacks=[lgb.early_stopping(50, verbose=False)])
        pred = np.expm1(model.predict(X.iloc[va]))
        score = rmsle(train["sales"].iloc[va].values, pred)
        scores.append(score)
        print(f"  [LightGBM] fold {fold}  RMSLE = {score:.4f}")
    print(f"  [LightGBM] mean RMSLE = {np.mean(scores):.4f}")
    return np.mean(scores)


def cv_prophet(train):
    """Prophet 单序列基线：取销量 top5 序列各拟合一个模型作传统方法参照。"""
    try:
        from prophet import Prophet
    except ImportError:
        print("  [Prophet] 未安装，跳过。")
        return None
    top = (train.groupby(GROUP_KEYS)["sales"].sum()
           .sort_values(ascending=False).head(5).index)
    scores = []
    for store, family in top:
        sub = train[(train["store_nbr"] == store) & (train["family"] == family)]
        sub = sub[["date", "sales"]].sort_values("date")
        if len(sub) < 200:
            continue
        cutoff = sub["date"].max() - pd.Timedelta(days=16)
        tr, va = sub[sub["date"] <= cutoff], sub[sub["date"] > cutoff]
        m = Prophet(yearly_seasonality=True, weekly_seasonality=True,
                    daily_seasonality=False)
        m.fit(tr.rename(columns={"date": "ds", "sales": "y"})[["ds", "y"]])
        fc = m.predict(va.rename(columns={"date": "ds"})[["ds"]])
        s = rmsle(va["sales"].values, fc["yhat"].values)
        scores.append(s)
        print(f"  [Prophet] store={store} family={family}  RMSLE = {s:.4f}")
    if scores:
        print(f"  [Prophet] mean RMSLE (top5) = {np.mean(scores):.4f}")
        return np.mean(scores)
    return None


# %% [code]
print("加载数据并构造特征……")
train_cv = prepare_train_frame()
print(f"训练样本：{len(train_cv):,} 行\n")

print("=== LightGBM（主方案）===")
lgb_score = cv_lightgbm(train_cv)
print("\n=== Prophet（传统基线）===")
prophet_score = cv_prophet(train_cv)

print("\n=== 对比小结 ===")
print(f"LightGBM CV RMSLE: {lgb_score:.4f}")
if prophet_score is not None:
    print(f"Prophet  CV RMSLE: {prophet_score:.4f}（仅 top5 序列，量级参考）")


# %% [markdown]
# ## 4. 全量训练 + 生成提交文件
#
# train 与 test 拼在一起做特征，test 前 16 天的滞后特征才能取到 train 末尾的真实销量。

# %% [code]
raw = load_raw()
oil = prepare_oil(raw["oil"])
holidays = prepare_holidays(raw["holidays"])

test = raw["test"].copy()
test["sales"] = np.nan
combined = pd.concat([raw["train"], test], ignore_index=True, sort=False)
combined = merge_features(combined, oil, holidays, raw["stores"])
print("构造特征……")
combined = build_features(combined, "sales")

test_ids = set(test["id"])
train_df = combined[~combined["id"].isin(test_ids)].copy()
test_df = combined[combined["id"].isin(test_ids)].copy()

train_df["sales_log"] = np.log1p(train_df["sales"].clip(lower=0))
train_df = train_df.dropna(subset=[c for c in train_df.columns if c.startswith("lag_")])

feat_cols, cat_cols = feature_columns(train_df)
train_df = encode_categoricals(train_df, cat_cols)
test_df = encode_categoricals(test_df, cat_cols)
for c in cat_cols:
    if str(train_df[c].dtype) == "category":
        test_df[c] = pd.Categorical(test_df[c], categories=train_df[c].cat.categories)

print(f"训练 LightGBM……（{len(train_df):,} 行，{len(feat_cols)} 个特征）")
model = lgb.LGBMRegressor(
    n_estimators=800, learning_rate=0.05, num_leaves=63,
    subsample=0.8, colsample_bytree=0.8, random_state=42)
model.fit(train_df[feat_cols], train_df["sales_log"])

pred = np.clip(np.expm1(model.predict(test_df[feat_cols])), 0, None)
submission = pd.DataFrame({"id": test_df["id"].values, "sales": pred}).sort_values("id")
# Kaggle Notebook 输出目录；本地跑改成 "submission.csv"
submission.to_csv("submission.csv", index=False)
print(f"已写出 submission.csv（{len(submission):,} 行）")

imp = (pd.Series(model.feature_importances_, index=feat_cols)
       .sort_values(ascending=False).head(15))
print("\nTop 15 特征重要性：")
print(imp.to_string())
