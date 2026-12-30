"""描述统计、Spearman 相关和 K-means 探索。全程不做上采样。"""
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from preprocess import CHANNELS, NAMES, GROUP, SCORE, Q6, Q10, CORE, EXTRA

CLASSES = ["负分", "零分", "正分"]


def audit_sample(items, data):
    zero = data[GROUP].eq(0)
    middle = items[Q10].eq(3).all(axis=1)
    counts = {
        "原始问卷": len(items),
        "核心题项有缺失": items[CORE].isna().any(axis=1).sum(),
        "辅助题项有缺失": items[EXTRA].isna().any(axis=1).sum(),
        "仅比较 11 项渠道答案时的重复行（首行以外）": items.duplicated(Q6).sum(),
        "比较 16 项核心答案时的重复行（首行以外）": items.duplicated(CORE).sum(),
        "比较全部 22 项答案时的重复行（首行以外）": items.duplicated().sum(),
        "Q10 平均分为零": zero.sum(),
        "其中五项均为中间选项": (zero & middle).sum(),
        "其中不同方向分值抵消": (zero & ~middle).sum(),
        "本轮分析保留": len(data),
    }
    return pd.DataFrame(counts.items(), columns=["项目", "份数"])


def bh_adjust(p):
    """将 11 个双侧检验作为一组，按 Benjamini–Hochberg 法调整 p 值。"""
    p = np.asarray(p)
    order = np.argsort(p)
    ranked = p[order] * len(p) / np.arange(1, len(p) + 1)
    adjusted = np.minimum.accumulate(ranked[::-1])[::-1]
    return np.minimum(1, adjusted[np.argsort(order)])


class SurveyAnalyzer:
    def __init__(self, data):
        self.x = data[CHANNELS]
        self.y = data[SCORE]
        self.group = data[GROUP]

    def distribution(self):
        freq = self.y.value_counts().reindex(np.arange(-10, 11) / 5, fill_value=0)
        groups = self.group.value_counts().reindex([-1, 0, 1], fill_value=0)
        scores = pd.DataFrame({"得分": freq.index, "人数": freq.values,
                               "占比": freq.values / len(self.y)})
        composition = pd.DataFrame({"分组": CLASSES, "人数": groups.values,
                                    "占比": groups.values / len(self.y)})
        return scores, composition

    def channels(self):
        rows, levels = [], []
        for col, label in zip(CHANNELS, NAMES):
            x = self.x[col]
            high = x >= 4
            a, b = self.y[high].mean(), self.y[~high].mean()
            rho, p = spearmanr(x, self.y)
            rows.append([col, label, x.mean(), x.std(), x.median(), high.sum(), high.mean(),
                         (~high).sum(), a, b, a-b, rho, p])
            for level in range(1, 6):
                scores = self.y[x == level]
                levels.append([col, label, level, len(scores), scores.mean(), scores.std()])
        tab = pd.DataFrame(rows, columns=[
            "变量", "渠道", "频率均值", "频率标准差", "频率中位数", "高频人数", "高频占比",
            "非高频人数", "高频组均分", "非高频组均分", "均分差", "Spearman相关", "双侧p"])
        tab["BH调整p"] = bh_adjust(tab["双侧p"])
        by_level = pd.DataFrame(levels, columns=[
            "变量", "渠道", "频率", "人数", "态度均分", "态度标准差"])
        corr = self.x.corr(method="spearman")
        corr.index = corr.columns = NAMES
        return tab, by_level, corr

    def cluster(self, seed=42):
        """只用 11 个渠道。按原量表的组内渠道总均值升序给组编号。"""
        X = StandardScaler().fit_transform(self.x)
        metrics, centers, shares = [], [], []
        with threadpool_limits(limits=1):
            for k in range(1, 9):
                model = KMeans(n_clusters=k, n_init=30, random_state=seed, algorithm="lloyd")
                labels = model.fit_predict(X)
                sil = silhouette_score(X, labels) if k > 1 else np.nan
                metrics.append([k, model.inertia_, sil])
                if k not in (2, 4):
                    continue
                profiles = self.x.groupby(labels).mean()
                order = profiles.mean(axis=1).sort_values().index
                for rank, lab in enumerate(order, 1):
                    mask = labels == lab
                    n = mask.sum()
                    ns = self.group[mask].value_counts().reindex([-1, 0, 1], fill_value=0)
                    key = [k, f"{k}组-{rank}", n]
                    centers.append(key + profiles.loc[lab].tolist())
                    shares.append(key + [self.y[mask].mean()] + ns.tolist() + (ns/n).tolist())
        stats = pd.DataFrame(metrics, columns=["K", "簇内平方和", "平均轮廓系数"])
        stats["相对上一组数的降幅"] = 1 - stats["簇内平方和"]/stats["簇内平方和"].shift()
        keys = ["K", "组别", "人数"]
        prof = pd.DataFrame(centers, columns=keys + NAMES)
        mix = pd.DataFrame(shares, columns=keys + ["态度均分"] +
                           [c+"人数" for c in CLASSES] + [c+"占比" for c in CLASSES])
        return stats, prof, mix
