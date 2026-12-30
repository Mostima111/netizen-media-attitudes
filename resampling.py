"""三个分类器 × 不处理、类别加权、折内随机上采样。运行 python resampling.py。"""
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support
from sklearn.model_selection import ParameterGrid
from threadpoolctl import threadpool_limits

from modeling import (ModelEvaluator, SEED, LABELS, CLASSES, TABLES,
                      candidates, describe_params)
from preprocess import CLEAN, save_csv

METHODS = ["不处理", "类别加权", "随机上采样"]
KEYS = ["模型", "处理方式"]
FILES = {
    "audit": "17_各折上采样核查", "grid": "18_三方案调参明细",
    "summary": "19_三方案比较", "detail": "20_三方案分类指标",
    "matrix": "21_三方案混淆矩阵", "matched": "22_固定参数比较"
}


def oversample(y, seed=SEED):
    """返回问卷编号。先保留全部原问卷，再从本训练子集的少数类中有放回地补抽。"""
    if not y.index.is_unique or set(y) != set(LABELS):
        raise ValueError("上采样前须有三个类别且问卷编号不能重复。")
    rng = np.random.RandomState(seed)
    target = int(y.value_counts().max())
    ids = [y.index.to_numpy()]
    for label in LABELS:
        pool = y.index[y == label].to_numpy()
        ids.append(rng.choice(pool, size=target - len(pool), replace=True))
    return np.concatenate(ids)


def counts(y):
    return y.value_counts().reindex(LABELS, fill_value=0).tolist()


def fit_model(base, params, method, X, y):
    """加权和上采样分开进行。逻辑回归的标准化器也在每次 fit 时重新估计。"""
    est = clone(base).set_params(**params)
    key = "lr__class_weight" if "lr__class_weight" in est.get_params() else "class_weight"
    est.set_params(**{key: "balanced" if method == "类别加权" else None})
    return est.fit(X, y)


class SamplingComparison:
    def __init__(self, data):
        # 复用首次建模的划分与参数网格，保持问卷顺序不变。
        self.split = ModelEvaluator(data)
        self.specs = {m: pair for m, pair in candidates().items() if m != "多数类基线"}
        self.audit = []
        self.folds = []
        for i, (train, valid) in enumerate(self.split.folds, 1):
            x, y = self.split.x, self.split.y
            raw = (x.iloc[train], y.iloc[train])
            extra = self.prepare(raw, y.iloc[valid], f"第{i}折", SEED+i)
            self.folds.append((raw, extra, x.iloc[valid], y.iloc[valid]))

    def prepare(self, raw, heldout, stage, seed):
        x, y = raw
        ids = oversample(y, seed)
        expanded = y.loc[ids]
        unique = pd.Index(ids).unique()
        overlap = len(unique.intersection(heldout.index))
        test_overlap = len(unique.intersection(self.split.test_y.index))
        if (set(unique) != set(y.index) or overlap or test_overlap or
                len(set(counts(expanded))) != 1 or not heldout.index.is_unique):
            raise ValueError(f"{stage} 核查失败，请检查采样范围与编号。")
        self.audit.append([stage, len(y), *counts(y), len(ids), *counts(expanded),
                           len(unique), len(heldout), *counts(heldout), overlap, test_overlap])
        return x.loc[ids], expanded

    def score_config(self, job):
        name, method, number, params = job
        base = self.specs[name][0]
        macro, acc = [], []
        for raw, extra, xv, yv in self.folds:
            x, y = extra if method == "随机上采样" else raw
            pred = fit_model(base, params, method, x, y).predict(xv)
            macro.append(f1_score(yv, pred, average="macro", labels=LABELS, zero_division=0))
            acc.append(accuracy_score(yv, pred))
        return [name, method, number, describe_params(params), np.mean(macro),
                np.std(macro), np.mean(acc), *macro, *acc]

    def tune(self, workers=4):
        jobs = []
        for name, (_, grid) in self.specs.items():
            structural = {k: v for k, v in grid.items() if not k.endswith("class_weight")}
            for method in METHODS:
                for i, params in enumerate(ParameterGrid(structural), 1):
                    jobs.append((name, method, i, params))

        # 同一折的每种参数配置都用同一批补抽编号。只在配置之间并行。
        with threadpool_limits(limits=1), ThreadPoolExecutor(max_workers=workers) as pool:
            rows = []
            for i, row in enumerate(pool.map(self.score_config, jobs), 1):
                rows.append(row)
                if i % 24 == 0 or i == len(jobs):
                    print(f"已验证 {i}/{len(jobs)} 组配置", flush=True)
        cols = KEYS + ["参数编号", "模型参数", "五折宏F1", "折间标准差", "五折准确率"]
        cols += [f"第{i}折{m}" for m in ["宏F1", "准确率"] for i in range(1, 6)]
        self.grid = pd.DataFrame(rows, columns=cols)
        indices = self.grid.groupby(KEYS, sort=False)["五折宏F1"].idxmax()
        self.grid["组内入选"] = self.grid.index.isin(indices)
        self.best = self.grid.loc[indices, cols[:7]].copy()
        self.chosen = [jobs[i] for i in indices]
        self.winner = self.best.loc[self.best["五折宏F1"].idxmax(), KEYS].tolist()

        # 控制其他参数不变。按上一轮在不处理和加权间的最佳配置作参照。
        previous = self.grid[self.grid["处理方式"] != "随机上采样"]
        anchor = previous.loc[previous.groupby("模型")["五折宏F1"].idxmax(), ["模型","参数编号"]]
        self.matched = self.grid.merge(anchor, on=["模型","参数编号"])[cols[:7]]
        return self.best

    def evaluate(self):
        if not hasattr(self, "chosen"):
            raise RuntimeError("必须先在训练集内完成参数选择。")
        s = self.split
        raw = (s.x, s.y)
        extra = self.prepare(raw, s.test_y, "完整训练集", SEED)
        totals, detail, matrix = [], [], []
        with threadpool_limits(limits=1):
            for name, method, _, params in self.chosen:
                x, y = extra if method == "随机上采样" else raw
                est = fit_model(self.specs[name][0], params, method, x, y)
                pred = est.predict(s.test_x)
                p, r, f, n = precision_recall_fscore_support(
                    s.test_y, pred, labels=LABELS, zero_division=0)
                cm = confusion_matrix(s.test_y, pred, labels=LABELS)
                totals.append([name, method, accuracy_score(s.test_y, pred), p.mean(),
                               r.mean(), f.mean(), *r, np.trace(cm)])
                for j, label in enumerate(CLASSES):
                    detail.append([name, method, label, n[j], p[j], r[j], f[j]])
                    matrix.append([name, method, label, *cm[j]])
        cols = KEYS + ["测试准确率", "宏精确率", "宏召回率", "测试宏F1"]
        cols += [c+"召回率" for c in CLASSES] + ["答对份数"]
        self.summary = self.best.merge(pd.DataFrame(totals, columns=cols), on=KEYS, validate="1:1")
        self.detail = pd.DataFrame(detail, columns=KEYS+["真实组别","人数","精确率","召回率","F1"])
        self.matrix = pd.DataFrame(matrix, columns=KEYS+["真实组别"]+["预测"+c for c in CLASSES])
        return self.summary

    def export(self):
        audit = pd.DataFrame(self.audit, columns=[
            "阶段","采样前条数","原负分","原零分","原正分","采样后条数","补后负分","补后零分","补后正分",
            "训练问卷去重数","当轮验证或测试条数","留出负分","留出零分","留出正分",
            "与当轮留出问卷重叠数","与最终测试问卷重叠数"])
        for key, title in FILES.items():
            save_csv(audit if key == "audit" else getattr(self, key), TABLES / (title+".csv"))


def main():
    test = SamplingComparison(pd.read_csv(CLEAN))
    test.tune()
    print("五折平均宏 F1 首选", *test.winner)
    print(test.evaluate().to_string(index=False))
    test.export()


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError) as exc:
        raise SystemExit(f"重采样实验失败。{exc}") from exc
