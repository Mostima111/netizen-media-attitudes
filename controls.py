"""加入 6 个背景变量的配对比较。运行 python controls.py 生成 23 至 30 号表。"""
import json

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
from threadpoolctl import threadpool_limits

from modeling import LABELS, CLASSES, SEED, TABLES
from preprocess import CHANNELS, CLEAN, save_csv
from resampling import SamplingComparison, FILES, KEYS, fit_model, oversample

FEATURES = ["age", "gender", "education", "affiliation", "interest", "cognition"]
NAMES = ["年龄段", "性别", "受教育程度", "政治面貌", "政治兴趣", "政治认知自评"]
OUT = ["23_控制变量填补核验", "24_加入控制变量调参明细", "25_控制变量前后对比",
       "26_固定原参数对比", "27_按准确率选参对比", "28_控制变量分类指标",
       "29_控制变量混淆矩阵", "30_控制变量参数与五折表现"]
POLICIES = ["各自按宏F1选参", "固定原参数", "各自按准确率选参"]


class WithControls(SamplingComparison):
    """与原实验共享训练、验证、测试编号及每次补抽的编号。"""
    def __init__(self, data):
        super().__init__(data)
        absent = set(FEATURES) - set(data)
        if absent:
            raise ValueError("缺少控制变量 " + ", ".join(sorted(absent)))
        self.controls = data.set_index("ID")[FEATURES].astype(float)
        for c, bounds in zip(FEATURES, [(1,10),(0,1),(1,5),(0,1),(1,5),(1,5)]):
            if not self.controls[c].dropna().isin(range(bounds[0], bounds[1]+1)).all():
                raise ValueError(f"{c} 中存在无效问卷选项。")
        self.logs = []
        for i, (raw, extra, valid, vy) in enumerate(self.folds):
            # 首先用未上采样的训练问卷求填充值，然后按原补抽编号取行。
            train_x, val_x = self.augment(raw[0], valid, f"第{i+1}折")
            expanded = train_x.loc[extra[1].index]
            self.folds[i] = ((train_x, raw[1]), (expanded, extra[1]), val_x, vy)

    def augment(self, train, hold, stage):
        if not train.index.intersection(hold.index).empty or not train.index.is_unique:
            raise ValueError("填补前请核查训练和留出编号。")
        a = self.controls.loc[train.index]
        b = self.controls.loc[hold.index]
        fill = a.median()
        for col in ["gender", "affiliation"]:
            fill[col] = a[col].mode().iloc[0]
        if fill.isna().any():
            raise ValueError("部分控制变量无法从训练数据估计填充值。")
        for col, title in zip(FEATURES, NAMES):
            self.logs.append([stage,title,len(a),int(a[col].isna().sum()),len(b),
                              int(b[col].isna().sum()),fill[col]])
        return (train.join(a.fillna(fill), validate="1:1"),
                hold.join(b.fillna(fill), validate="1:1"))


def select(grid, objective):
    # 所有选择只读交叉验证表；并列时保留参数网格中较早出现的一项。
    idx = grid.groupby(KEYS, sort=False)[objective].idxmax()
    return grid.loc[idx].set_index(KEYS)


def paired_accuracy(old, new, truth):
    """按问卷成对重抽。三项概率分别为改对、改错、是否答对不变。"""
    a, b = old == truth, new == truth
    gain = int((~a & b).sum())
    loss = int((a & ~b).sum())
    n = len(truth)
    p = np.array([gain, loss, n-gain-loss], dtype=float)/n
    draws = np.random.default_rng(SEED).multinomial(n, p, size=20000)
    limits = np.quantile(100*(draws[:,0]-draws[:,1])/n, [.025,.975])
    return [int(a.sum()),int(b.sum()),gain,loss,gain-loss,*limits]


def compare(experiment, orig_grid):
    """固定三种比较规则，统一评分。只保存分组统计和混淆矩阵。"""
    s = experiment.split
    old_f, new_f = [select(g, "五折宏F1") for g in (orig_grid, experiment.grid)]
    old_acc, new_acc = [select(g, "五折准确率") for g in (orig_grid, experiment.grid)]
    # 同编号须对应完全相同的模型参数。按原参数查找增加变量后的验证成绩。
    old_key = KEYS + ["参数编号"]
    expected = orig_grid.set_index(old_key)["模型参数"].sort_index()
    actual = experiment.grid.set_index(old_key)["模型参数"].sort_index()
    if not expected.equals(actual):
        raise ValueError("参数网格不匹配，先运行 resampling.py 重新生成参照表。")
    new_fixed = (experiment.grid.set_index(old_key)
                 .loc[old_f.reset_index().set_index(old_key).index].reset_index().set_index(KEYS))
    plans = [(old_f, new_f), (old_f, new_fixed), (old_acc, new_acc)]
    augmented = experiment.augment(s.x, s.test_x, "完整训练集")
    if any(list(x.columns) != CHANNELS + FEATURES for x in augmented):
        raise ValueError("扩展模型的输入必须是 11 个渠道和指定的 6 个控制变量。")
    designs = {11:(s.x, s.test_x), 17:augmented}
    training_ids = oversample(s.y, SEED)
    if not pd.Index(training_ids).intersection(s.test_y.index).empty:
        raise ValueError("训练问卷与测试问卷重叠。")
    y = s.test_y.to_numpy()
    cache = {}

    def predict(size, key, row):
        model, method = key
        params = json.loads(row["模型参数"])
        if model == "逻辑回归":
            params = {"lr__C": params["C"]}
        token = (size, model, method, row["参数编号"])
        if token not in cache:
            train, test = designs[size]
            ids = training_ids if method == "随机上采样" else s.y.index
            est = fit_model(experiment.specs[model][0], params, method, train.loc[ids], s.y.loc[ids])
            cache[token] = est.predict(test)
        return cache[token]

    detail, matrices, validation, output = [], [], [], []
    with threadpool_limits(limits=1):
        for policy, (before, after) in zip(POLICIES, plans):
            rows = []
            for key in before.index:
                results, preds = [], []
                for size, selected in [(11,before), (17,after)]:
                    row = selected.loc[key]
                    pred = predict(size, key, row)
                    preds.append(pred)
                    p, r, f, n = precision_recall_fscore_support(y, pred, labels=LABELS, zero_division=0)
                    cm = confusion_matrix(y,pred,labels=LABELS)
                    meta = [policy, *key, size]
                    for j, label in enumerate(CLASSES):
                        detail.append(meta+[label,n[j],p[j],r[j],f[j]])
                        matrices.append(meta+[label,*cm[j]])
                    validation.append(meta+[row["参数编号"],row["模型参数"],row["五折准确率"],row["五折宏F1"]])
                    results.append([(pred==y).mean(),f.mean(),row["五折准确率"],row["五折宏F1"]])
                (a0,f0,ac0,fc0),(a1,f1,ac1,fc1) = results
                rows.append([*key,a0,a1,(a1-a0)*100,f0,f1,f1-f0,
                             *paired_accuracy(*preds, y),ac0,ac1,fc0,fc1])
            cols = KEYS + ["原准确率","新准确率","变化百分点","原宏F1","新宏F1","宏F1变化",
                           "原答对","新答对","改对","改错","净增","差值下限百分点","差值上限百分点",
                           "原五折准确率","新五折准确率","原五折宏F1","新五折宏F1"]
            output.append(pd.DataFrame(rows, columns=cols))
    meta_cols = ["选参规则", *KEYS, "特征数"]
    extra = [pd.DataFrame(detail, columns=meta_cols+["真实组别","人数","精确率","召回率","F1"]),
             pd.DataFrame(matrices, columns=meta_cols+["真实组别"]+["预测"+c for c in CLASSES]),
             pd.DataFrame(validation, columns=meta_cols+["参数编号","模型参数","五折准确率","五折宏F1"])]
    audit = pd.DataFrame(experiment.logs, columns=[
        "阶段","变量","训练份数","训练缺失","留出份数","留出缺失","训练填充值"])
    return [audit, experiment.grid, *output, *extra]


def main():
    data = pd.read_csv(CLEAN)
    previous = TABLES / (FILES["grid"]+".csv")
    if not previous.exists():
        raise FileNotFoundError("缺少 11 变量的五折成绩，请先执行 python resampling.py。")
    experiment = WithControls(data)
    experiment.tune()
    results = compare(experiment, pd.read_csv(previous))
    reference = pd.read_csv(TABLES / (FILES["summary"]+".csv")).set_index(KEYS)
    baseline = results[2].set_index(KEYS)
    for c1,c2 in [("原准确率","测试准确率"),("原宏F1","测试宏F1")]:
        if not np.allclose(baseline[c1], reference.loc[baseline.index,c2],rtol=0,atol=1e-10):
            raise ValueError("未能复现 11 项渠道变量的模型，请检查输入数据与表 18、19。")
    for title, tab in zip(OUT, results):
        save_csv(tab, TABLES / (title+".csv"))
    print(results[2].round(4).to_string(index=False))


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError) as exc:
        raise SystemExit(f"实验中止。{exc}") from exc
