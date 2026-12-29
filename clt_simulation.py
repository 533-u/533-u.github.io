"""
任務A：用模擬觀察中央極限定理（擲一顆公平骰子）

設定
- 母體：一顆公平骰子，點數 1~6 各自機率 1/6（母體平均 3.5，母體標準差約 1.708）
- 每組擲 n 次，n = 1、5、30；每組算出一個平均點數（樣本平均數）
- 每種 n 各重複 1000 組
- 工具：Python 3 + NumPy + pandas + matplotlib
- 亂數種子：2026（固定種子，任何人重跑都會得到完全相同的結果）

輸出（相對於本程式所在的資料夾）
- simulation_data.csv ：每一組的擲骰結果與該組平均
- summary.csv         ：每種 n 的平均、標準差、最小值、最大值，以及理論標準誤
- figures/hist_n1.png、figures/hist_n5.png、figures/hist_n30.png ：三張直方圖
- figures/hist_compare.png ：三張圖並排（同一個橫軸範圍，方便比較）
"""
from pathlib import Path

import logging

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SEED = 2026
N_GROUPS = 1000
ROLLS_PER_GROUP = [1, 5, 30]
OUT = Path(__file__).resolve().parent
FIG = OUT / "figures"
FIG.mkdir(exist_ok=True)

# 中文字型：依序嘗試常見字型，找不到就用預設字型
plt.rcParams["font.sans-serif"] = [
    "Microsoft JhengHei", "PingFang TC", "Noto Sans CJK TC",
    "WenQuanYi Zen Hei", "Arial Unicode MS", "DejaVu Sans",
]
plt.rcParams["axes.unicode_minus"] = False

logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)

rng = np.random.default_rng(SEED)

# 理論值
faces = np.arange(1, 7)
mu = faces.mean()                 # 3.5
sigma = faces.std()               # 母體標準差 ≈ 1.708

rows, summary, means_by_n = [], [], {}
for n in ROLLS_PER_GROUP:
    rolls = rng.integers(1, 7, size=(N_GROUPS, n))   # 每列是一組，共 n 次擲骰
    means = rolls.mean(axis=1)                        # 每組的平均點數
    means_by_n[n] = means
    for i in range(N_GROUPS):
        rows.append({
            "每組擲次數": n,
            "組別": i + 1,
            "各次點數": " ".join(map(str, rolls[i])),
            "平均點數": round(float(means[i]), 4),
        })
    summary.append({
        "每組擲次數": n,
        "組數": N_GROUPS,
        "平均數的平均": round(means.mean(), 4),
        "平均數的標準差": round(means.std(ddof=1), 4),
        "最小值": round(means.min(), 4),
        "最大值": round(means.max(), 4),
        "理論平均": mu,
        "理論標準誤(σ/√n)": round(sigma / np.sqrt(n), 4),
    })

pd.DataFrame(rows).to_csv(OUT / "simulation_data.csv", index=False, encoding="utf-8-sig")
summary_df = pd.DataFrame(summary)
summary_df.to_csv(OUT / "summary.csv", index=False, encoding="utf-8-sig")
print(summary_df.to_string(index=False))


def draw(ax, n, means):
    # 平均點數的可能值間隔是 1/n，讓每個長條剛好對應一個可能值
    step = 1 / n
    edges = np.arange(1 - step / 2, 6 + step, step)
    ax.hist(means, bins=edges, color="#4C78A8", edgecolor="white", linewidth=0.5)
    ax.axvline(means.mean(), color="#E45756", linestyle="--", linewidth=1.5,
               label=f"模擬平均 = {means.mean():.3f}")
    ax.set_xlim(0.5, 6.5)
    ax.set_xticks(range(1, 7))
    ax.set_xlabel("每組的平均點數")
    ax.set_ylabel("組數（共 1000 組）")
    ax.set_title(f"每組擲 {n} 次，重複 {N_GROUPS} 組\n標準差 = {means.std(ddof=1):.3f}")
    ax.legend(loc="upper right", fontsize=9, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)


for n in ROLLS_PER_GROUP:
    fig, ax = plt.subplots(figsize=(6.4, 4.2), dpi=150)
    draw(ax, n, means_by_n[n])
    fig.tight_layout()
    fig.savefig(FIG / f"hist_n{n}.png")
    plt.close(fig)

fig, axes = plt.subplots(1, 3, figsize=(15, 4.4), dpi=150)
for ax, n in zip(axes, ROLLS_PER_GROUP):
    draw(ax, n, means_by_n[n])
fig.suptitle(f"擲公平骰子的樣本平均數分配（亂數種子 {SEED}）", fontsize=13)
fig.tight_layout()
fig.savefig(FIG / "hist_compare.png")
plt.close(fig)
print("完成：CSV 在程式所在的資料夾，圖片在 figures 資料夾")
