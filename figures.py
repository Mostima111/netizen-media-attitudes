"""研究图表。作图函数只接收已汇总的统计量，不更改答卷。"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

from preprocess import NAMES, ROOT
from analysis import CLASSES

INK = "#142E45"
GRAY = "#49647A"
GRID = "#DAE4EA"
BLUE = "#3166A1"
TEAL = "#087E77"
ORANGE = "#CA602D"
ZERO = "#C8D7E4"
LIGHT = "#B2D1DD"
COLORS = [BLUE, ZERO, ORANGE]
GROUP_TITLES = ["相对低频", "相对高频", "整体低频", "各项接近 3 分", "短视频突出", "整体高频"]
CHART_FILES = [
    "01_渠道使用频率", "02_态度得分分布", "03_各频率下的态度均分", "04_高频与非高频",
    "05_渠道与态度的秩相关", "06_渠道间的秩相关", "07_聚类数量比较", "08_各组渠道偏好", "09_各组态度构成"
]


def configure():
    installed = {f.name for f in font_manager.fontManager.ttflist}
    preferred = ["Noto Sans SC", "Microsoft YaHei", "PingFang SC", "Noto Sans CJK SC",
                 "Source Han Sans SC", "SimHei", "WenQuanYi Micro Hei", "SimSun", "Songti SC"]
    available = [f for f in preferred if f in installed]
    if not available:
        raise RuntimeError("未检测到中文字体。请先安装思源黑体或 Noto Sans CJK SC。")
    matplotlib.rcParams.update({
        "font.family": available[0], "font.size": 11, "text.color": INK,
        "axes.labelcolor": GRAY, "axes.titlecolor": INK, "axes.unicode_minus": False,
        "xtick.color": GRAY, "ytick.color": GRAY, "axes.spines.top": False,
        "axes.spines.right": False, "axes.spines.bottom": False, "axes.spines.left": False,
        "xtick.major.size": 0, "ytick.major.size": 0, "axes.axisbelow": True,
        "grid.color": GRID, "grid.linewidth": .75, "figure.facecolor": "white"
    })


def canvas(title, subtitle, height=6.7):
    fig = plt.figure(figsize=(11.6, height))
    fig.text(.04, 1-.24/height, title, fontsize=19, weight="bold", va="top")
    fig.text(.04, 1-.70/height, subtitle, color=GRAY, fontsize=11, va="top")
    return fig


def save_plot(fig, number):
    target = ROOT / "figures" / (CHART_FILES[number-1] + ".png")
    target.parent.mkdir(exist_ok=True)
    fig.savefig(target, dpi=200, facecolor="white")
    plt.close(fig)
    return target


def usage(tab):
    t = tab.sort_values("频率均值", ascending=False)
    fig = canvas("11 类信息渠道的使用频率", "按平均频率从高到低排序。1 分为从不使用，5 分为每天使用。4 分及以上计为高频。")
    ax = fig.add_axes([.22, .10, .53, .69])
    y = np.arange(len(t))
    ax.barh(y, t["频率均值"], height=.57, color=[TEAL if i < 2 else BLUE for i in y])
    ax.set(yticks=y, yticklabels=t["渠道"], ylim=(len(t)-.5, -.5), xticks=range(6), xlim=(0, 5))
    ax.grid(axis="x")
    ax.tick_params(axis="y", pad=10, colors=INK)
    for pos, s in [(0, "平均频率（分）"), (1.19, "高频人数"), (1.39, "高频占比")]:
        ax.text(pos, 1.03, s, transform=ax.transAxes, ha="right" if pos else "left",
                color=GRAY, fontsize=10.5, weight="bold")
    for i, (_, row) in enumerate(t.iterrows()):
        mean = row["频率均值"]
        ax.text(mean+.07, i, f"{mean:.2f}", va="center", weight="bold")
        for pos, s in [(1.19, f"{row['高频人数']:,}"), (1.39, f"{row['高频占比']:.1%}")]:
            ax.text(pos, i, s, transform=ax.get_yaxis_transform(), ha="right", va="center")
    return fig


def distribution(scores, composition):
    fig = canvas("五道态度题的综合得分分布", "每份问卷取五项同向计分的平均值，相邻分值相差 0.2 分。下方按得分的正负与零汇总。", 6.6)
    ax = fig.add_axes([.094, .34, .86, .46])
    positions = scores["得分"].to_numpy()
    ax.bar(positions, scores["人数"], width=.165, color=[COLORS[int(np.sign(v))+1] for v in positions])
    for x, n in zip(positions, scores["人数"]):
        ax.text(x, n+12, str(n), ha="center", va="bottom", fontsize=9)
    ax.set(xlim=(-2.14, 2.14), ylim=(0, scores["人数"].max()*1.16), xticks=positions[::2],
           ylabel="问卷数（份）")
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}"))
    ax.grid(axis="y")
    ax2 = fig.add_axes([.094, .08, .86, .155])
    ax2.set(xlim=(0, 1), ylim=(-.65, .65))
    left = 0
    for i, row in composition.iterrows():
        r = row["占比"]
        ax2.barh(0, r, left=left, height=1.12, color=COLORS[i], edgecolor="white", linewidth=2)
        ax2.text(left+r/2, 0, f"{row['分组']}组   {r:.1%}\n{row['人数']:,} 份", fontsize=11.5,
                 color=INK if i == 1 else "white", weight="bold", va="center", ha="center", linespacing=1.55)
        left += r
    ax2.axis("off")
    return fig


def trends(levels, overall):
    fig = canvas("从不使用到每天使用，态度均分怎样变动？",
                 "横轴为各渠道的使用频率，纵轴为各档受访者的态度均分。所有小图使用相同的纵轴。", 8.35)
    axes = fig.subplots(3, 4)
    fig.subplots_adjust(left=.085, right=.965, top=.803, bottom=.075, wspace=.27, hspace=.70)
    for i, label in enumerate(NAMES):
        ax = axes.flat[i]
        t = levels[levels["渠道"] == label]
        ax.axhline(overall, ls="--", color="#8AA0B1", lw=1.2)
        ax.plot(t["频率"], t["态度均分"], "o-", color=TEAL, ms=6.4, lw=2.1,
                markeredgecolor="white", markeredgewidth=1)
        ax.set(xticks=range(1, 6), xlim=(.7, 5.3), yticks=[-.4, -.3, -.2, -.1, 0], ylim=(-.40, .015))
        ax.set_title(label, loc="left", fontsize=11.5, weight="bold", pad=8)
        ax.tick_params(labelsize=9, labelleft=(i%4==0))
        ax.grid(axis="y", alpha=.65)
    note = axes.flat[-1]
    note.axis("off")
    note.text(.02, 1.03, "使用频率", transform=note.transAxes, weight="bold", va="top")
    note.text(.02, .79, "1  从不      2  很少\n3  偶尔      4  经常\n5  每天", linespacing=1.72,
              transform=note.transAxes, fontsize=10.5, va="top", color=GRAY)
    note.text(.02, -.01, f"虚线为总均分 {overall:.3f}", transform=note.transAxes, fontsize=10, color=GRAY)
    return fig


def contrast(tab):
    t = tab.sort_values("高频组均分").reset_index(drop=True)
    fig = canvas("高频组与非高频组的态度均分相差多少？",
                 "同一渠道内比较。高频为 4 至 5 分，非高频为 1 至 3 分。右侧差值为高频组减去非高频组，单位为分。", 7.0)
    ax = fig.add_axes([.22, .105, .44, .69])
    y = np.arange(len(t))
    a, b = t["高频组均分"], t["非高频组均分"]
    ax.hlines(y, a, b, color="#96B0C0", lw=2)
    ax.scatter(b, y, s=64, facecolor="white", edgecolor=BLUE, lw=2, label="非高频", zorder=3)
    ax.scatter(a, y, s=64, c=TEAL, label="高频", zorder=4)
    ax.set(xlim=(-.29, -.12), ylim=(len(t)-.5, -.5), yticks=y, yticklabels=t["渠道"],
           xticks=[-.28, -.25, -.22, -.19, -.16, -.13])
    ax.grid(axis="x")
    ax.tick_params(axis="y", pad=10, colors=INK)
    ax.legend(loc="lower left", bbox_to_anchor=(-.02, 1.005), frameon=False, ncol=2, borderaxespad=0)
    for pos, col, title in [(1.23, "非高频组均分", "非高频"), (1.45, "高频组均分", "高频"), (1.69, "均分差", "差值")]:
        ax.text(pos, 1.03, title, transform=ax.transAxes, ha="right", color=GRAY, weight="bold")
        for i, v in enumerate(t[col]):
            delta = title == "差值"
            ax.text(pos, i, f"{v:+.3f}" if delta else f"{v:.3f}", transform=ax.get_yaxis_transform(),
                    va="center", ha="right", color=(TEAL if v<0 else ORANGE) if delta else INK,
                    weight="bold" if delta else "normal")
    return fig


def association(tab):
    t = tab.sort_values("Spearman相关")
    fig = canvas("单个渠道与态度得分的相关程度", "Spearman 秩相关系数。负值表示使用越频繁时得分通常越低，正值表示得分通常越高。")
    ax = fig.add_axes([.22, .115, .735, .69])
    y = np.arange(len(t))
    r = t["Spearman相关"]
    ax.barh(y, r, height=.56, color=[BLUE if v<0 else ORANGE for v in r])
    ax.axvline(0, color=GRAY, lw=1)
    ax.set(yticks=y, yticklabels=t["渠道"], ylim=(len(t)-.5, -.5),
           xticks=[-.20, -.15, -.10, -.05, 0, .05, .10], xlim=(-.208, .118))
    ax.tick_params(axis="y", pad=10, colors=INK)
    ax.grid(axis="x")
    for i, v in enumerate(r):
        ax.text(v + np.sign(v)*.005, i, f"{v:+.3f}", ha="right" if v<0 else "left",
                va="center", weight="bold", fontsize=10.5)
    return fig


def channel_heatmap(corr):
    fig = canvas("哪些渠道的使用频率关联更强？",
                 "格中为两种使用频率的 Spearman 秩相关系数。同一渠道的自相关留空，蓝色越深表示正相关越强。", 8.15)
    ax = fig.add_axes([.22, .065, .74, .72])
    labels = ["门户\n网站", "纸质\n报刊", "电视\n广播", "微信", "微博", "西方\n媒体", "新闻\n客户端",
              "专业\n论坛", "短视频", "弹幕\n视频", "境外及\n港台中文"]
    m = corr.to_numpy().copy()
    np.fill_diagonal(m, np.nan)
    cmap = LinearSegmentedColormap.from_list("corr", [(0, "#F5D7C2"), (.125, "#F6FAFD"),
                                                     (.52, "#A9D2E4"), (1, "#164B82")])
    ax.imshow(m, cmap=cmap, vmin=-.1, vmax=.7, aspect="auto")
    ax.set(xticks=range(11), xticklabels=labels, yticks=range(11), yticklabels=NAMES)
    ax.tick_params(top=True, labeltop=True, labelbottom=False, labelsize=10, pad=7)
    for j in np.arange(.5, 10.6, 1):
        ax.axvline(j, color="white", lw=1.35)
        ax.axhline(j, color="white", lw=1.35)
    for i, row in enumerate(m):
        for j, r in enumerate(row):
            if i != j:
                ax.text(j, i, f"{r:.2f}", va="center", ha="center", fontsize=10.2,
                        color="white" if r > .48 else INK, weight="bold" if abs(r) > .4 else "normal")
    return fig


def k_diagnostics(metrics):
    fig = canvas("聚类数量如何选择？", "左图观察增加组数后组内差异的降幅，右图比较各组的分离程度。轮廓系数越高，组间区分通常越清楚。", 5.4)
    left, right = fig.subplots(1, 2)
    fig.subplots_adjust(left=.094, right=.955, top=.69, bottom=.18, wspace=.30)
    for ax, field, title, color in [
        (left, "簇内平方和", "簇内平方和", BLUE),
        (right, "平均轮廓系数", "平均轮廓系数", TEAL)
    ]:
        t = metrics.dropna(subset=[field])
        ax.plot(t["K"], t[field], marker="o", ms=7, color=color, lw=2.2, markeredgecolor="white")
        ax.set_title(title, weight="bold", fontsize=12, loc="left", pad=12)
        ax.set(xticks=t["K"], xlabel="组数 K", xlim=(t["K"].min()-.35, 8.35))
        ax.grid(axis="y")
        ax.tick_params(labelsize=10)
        ax.xaxis.labelpad = 9
        if ax is left:
            ax.set_ylim(20000, 45000)
            ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:,.0f}"))
        else:
            ax.set_ylim(.08, .23)
        for k in [2, 4]:
            val = t.loc[t.K == k, field].iloc[0]
            ax.scatter(k, val, s=76, c=ORANGE, zorder=4, edgecolor="white")
            ax.annotate(f"{val:,.0f}" if ax is left else f"{val:.3f}", (k, val),
                        xytext=(11, 9), textcoords="offset points", ha="left",
                        fontsize=10.5, color=ORANGE, weight="bold")
    return fig


def cluster_centers(profiles):
    fig = canvas("两组和四组方案下的渠道使用特征",
                 "颜色越深表示使用越频繁。格内为原始 1 至 5 分量表的组内均值。分组仅使用渠道频率，未使用态度得分。", 7.6)
    matrices = [profiles.loc[profiles.K == k, NAMES].to_numpy().T for k in (2, 4)]
    cmap = LinearSegmentedColormap.from_list("levels", ["#F6FAFD", "#C8E9E2", "#6CBBB4", "#00726F", "#074048"])
    for ix, (lo, width, k) in enumerate([(.22, .222, 2), (.495, .466, 4)]):
        ax = fig.add_axes([lo, .065, width, .68])
        vals = matrices[ix]
        ax.imshow(vals, cmap=cmap, aspect="auto", vmin=1, vmax=5)
        names = GROUP_TITLES[:2] if k == 2 else GROUP_TITLES[2:]
        ax.set(xticks=range(k), xticklabels=names, yticks=range(11))
        if k == 2:
            ax.set_yticklabels(NAMES)
        ax.tick_params(labeltop=True, labelbottom=False, labelleft=(k==2), pad=7, labelsize=10)
        ax.text(.5, 1.102, f"K = {k}", transform=ax.transAxes, ha="center", fontsize=13, weight="bold", color=TEAL)
        for row, v in enumerate(vals):
            for j, n in enumerate(v):
                ax.text(j, row, f"{n:.2f}", va="center", ha="center", fontsize=10.7,
                        color="white" if n>=3.54 else INK)
        for j in np.arange(.5, 10.6):
            ax.axhline(j, color="white", lw=1.6)
        for j in np.arange(.5, k-.5):
            ax.axvline(j, color="white", lw=1.6)
    return fig


def cluster_shares(shares):
    fig = canvas("不同渠道使用群体的态度构成",
                 "每一行对应一个组，按组内人数计算比例。两种方案分别对同一批问卷聚类，组名按使用频率特征概括。", 6.55)
    ax = fig.add_axes([.235, .103, .575, .675])
    positions = [0, 1, 2.65, 3.65, 4.65, 5.65]
    ax.set(xlim=(0, 1), ylim=(6.25, -.65))
    ax.axis("off")
    for pos, t in [(-.335, "方案"), (-.014, "使用特征"), (.025, "组内占比"), (1.13, "人数"), (1.27, "均分")]:
        ax.text(pos, 1.04, t, transform=ax.transAxes, color=GRAY, weight="bold", ha="right" if pos>1 or pos==-.014 else "left")
    for j, s in enumerate(CLASSES):
        x = .207+j*.21
        ax.scatter(x, 1.058, s=80, marker="s", color=COLORS[j], transform=ax.transAxes, clip_on=False)
        ax.text(x+.023, 1.04, s, transform=ax.transAxes, fontsize=10.5)
    ax.plot([-.34, 1.27], [1.825]*2, transform=ax.get_yaxis_transform(), lw=1, clip_on=False, color=GRID)
    for i, (_, row) in enumerate(shares.iterrows()):
        y = positions[i]
        if i in (0, 2):
            ax.text(-.335, y, f"K = {int(row['K'])}", va="center", weight="bold", color=TEAL)
        ax.text(-.014, y, GROUP_TITLES[i], ha="right", va="center", fontsize=10.8)
        offset = 0
        for j, name in enumerate(CLASSES):
            val = row[name+"占比"]
            ax.barh(y, val, left=offset, color=COLORS[j], height=.69, edgecolor="white")
            ax.text(offset+val/2, y, f"{val:.1%}", va="center", ha="center",
                    color=INK if j==1 else "white", fontsize=10.7, weight="bold")
            offset += val
        ax.text(1.13, y, f"{row['人数']:,}", va="center", ha="right")
        ax.text(1.27, y, f"{row['态度均分']:.3f}", va="center", ha="right")
    return fig
