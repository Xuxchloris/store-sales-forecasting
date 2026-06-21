"""
探索性数据分析（EDA）：缺失值、季节性、趋势可视化。

产出图表到 figures/，对应简历里"处理含缺失值与季节性的销售数据"这条 ——
跑完看图能让你在面试时讲清数据长什么样、为什么要这么处理。
"""

import os
import matplotlib

matplotlib.use("Agg")  # 无界面环境也能出图
import matplotlib.pyplot as plt
import seaborn as sns

from data import load_raw, prepare_oil

FIG_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "figures")
os.makedirs(FIG_DIR, exist_ok=True)
sns.set_theme(style="whitegrid")


def main():
    raw = load_raw()
    train = raw["train"]

    # 1) 缺失值概览
    print("=== 各表缺失值 ===")
    print("train:\n", train.isna().sum())
    print("oil 缺失:", raw["oil"]["dcoilwtico"].isna().sum(), "/", len(raw["oil"]))

    # 2) 整体销量趋势（按天聚合）
    daily = train.groupby("date")["sales"].sum()
    plt.figure(figsize=(14, 4))
    daily.plot()
    plt.title("Total daily sales over time (trend + yearly seasonality)")
    plt.ylabel("sales")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "daily_sales_trend.png"), dpi=120)
    plt.close()

    # 3) 周内季节性：星期几的平均销量
    train["dayofweek"] = train["date"].dt.dayofweek
    plt.figure(figsize=(8, 4))
    train.groupby("dayofweek")["sales"].mean().plot(kind="bar")
    plt.title("Average sales by day of week (weekly seasonality)")
    plt.xlabel("0=Mon ... 6=Sun")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "weekly_seasonality.png"), dpi=120)
    plt.close()

    # 4) 月度季节性
    train["month"] = train["date"].dt.month
    plt.figure(figsize=(8, 4))
    train.groupby("month")["sales"].mean().plot(kind="bar")
    plt.title("Average sales by month (monthly seasonality)")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "monthly_seasonality.png"), dpi=120)
    plt.close()

    # 5) 油价填充前后对比（缺失值处理）
    oil_raw = raw["oil"].set_index("date").sort_index()
    oil_filled = prepare_oil(raw["oil"]).set_index("date")
    plt.figure(figsize=(14, 4))
    plt.plot(oil_filled.index, oil_filled["dcoilwtico"], label="filled", alpha=0.7)
    plt.plot(oil_raw.index, oil_raw["dcoilwtico"], ".", label="raw (has gaps)", ms=2)
    plt.title("Oil price: raw vs forward-filled")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "oil_fill.png"), dpi=120)
    plt.close()

    print(f"\n图表已保存到 {FIG_DIR}")


if __name__ == "__main__":
    main()
