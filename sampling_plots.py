"""用重采样汇总表绘制两张对照图。"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import PercentFormatter
from figures import configure, canvas, INK, BLUE, TEAL, ORANGE, GRAY, GRID
from resampling import METHODS, FILES, CLASSES, TABLES
from preprocess import ROOT

COLORS = dict(zip(METHODS, [GRAY, BLUE, TEAL]))
Y = np.array([0, 1, 2, 3.65, 4.65, 5.65, 7.30, 8.30, 9.30])


def layout(title, subtitle, df):
    fig = canvas(title, subtitle, 6.7)
    left = fig.add_axes([.043, .118, .24, .655])
    left.set(xlim=(0, 1), ylim=(9.97, -.67))
    left.axis("off")
    for x, label in [(0, "模型"), (.42, "处理方式")]:
        left.text(x, 1.045, label, transform=left.transAxes, fontsize=11, weight="bold")
    for i, (model, method) in enumerate(df[["模型", "处理方式"]].values):
        if i % 3 == 0:
            left.text(0, Y[i], model, weight="bold", va="center")
        left.text(.42, Y[i], method, color=COLORS[method], va="center",
                  weight="bold" if method == METHODS[2] else "normal")
    for y in [2.825, 6.475]:
        left.plot([0, 3.82], [y,y], color=GRID, lw=.8, clip_on=False)
    return fig


def draw():
    configure()
    df = pd.read_csv(TABLES / (FILES["summary"] + ".csv"))
    fig = layout("三种类别处理方式的表现",
                 "每种方案在训练集内独立调参。五折验证用于选择参数，测试集的 758 份问卷在各方案中保持不变。", df)
    for j, metric in enumerate(["五折宏F1", "测试宏F1", "测试准确率"]):
        ax = fig.add_axes([.28+j*.235, .118, .201, .655])
        acc = j == 2
        ax.set_facecolor("none")
        ax.set(yticks=[], ylim=(9.97, -.67), xlim=(0, .82 if acc else .565))
        ax.set_xticks([0, .2, .4, .6] if acc else [0, .1, .2, .3, .4])
        if acc:
            ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.grid(axis="x")
        ax.tick_params(axis="x", labelsize=9)
        ax.text(0, 1.045, metric.replace("F1", " F1"), transform=ax.transAxes, fontsize=11, weight="bold")
        for y, val, method in zip(Y, df[metric], df["处理方式"]):
            ax.barh(y, val, height=.49, color=COLORS[method])
            ax.text(val+.013, y, f"{val:.2%}" if acc else f"{val:.3f}", va="center", fontsize=10)
    fig.text(.043, .032, "宏 F1 对负分、零分、正分三组等权。准确率按所有答卷中预测正确的比例计算。", fontsize=10, color=GRAY)
    output = ROOT / "figures"
    output.mkdir(exist_ok=True)
    fig.savefig(output / "12_重采样方案对比.png", dpi=200)
    plt.close(fig)

    cm = pd.read_csv(TABLES / (FILES["matrix"] + ".csv"))
    fig = layout("哪一组的识别率发生了变化？",
                 "列按真实得分分组。格内为这一组的召回率和答对份数，颜色越深，表示该组被正确识别的比例越高。", df)
    cmap = LinearSegmentedColormap.from_list("recall", ["#EFF4F6", "#A7DBD4", "#237D77", "#064442"])
    ax = fig.add_axes([.275, .118, .68, .655])
    ax.set(xlim=(0,3), ylim=(9.97, -.67))
    ax.axis("off")
    for j, label in enumerate(CLASSES):
        n = cm.iloc[j, 3:].sum()
        ax.text((j+.5)/3, 1.045, f"{label}组（{n} 份）", transform=ax.transAxes,
                ha="center", weight="bold")
        for i, val in enumerate(df[label+"召回率"]):
            count = cm.iloc[3*i+j, 3+j]
            ax.add_patch(plt.Rectangle((j+.01,Y[i]-.444), .98, .888, color=cmap(val), lw=0))
            ax.text(j+.5, Y[i], f"{val:.1%}   ·   {count} 份", va="center", ha="center",
                    color="white" if val > .58 else INK, fontsize=10.8)
    fig.text(.043, .044, "同一行的三个百分比分母不同。每组召回率等于本组答对的份数除以本组实际份数。", fontsize=10, color=GRAY)
    fig.savefig(output / "13_重采样与分组召回率.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    draw()
