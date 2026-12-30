"""11 类信息渠道预测 Q10 的三组得分。python modeling.py 可独立运行。"""
import json
import numpy as np
import pandas as pd
from joblib import parallel_backend
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support, accuracy_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from threadpoolctl import threadpool_limits
from preprocess import ROOT, CHANNELS, GROUP, CLEAN, save_csv

SEED = 42
LABELS = [-1, 0, 1]
CLASSES = ["负分", "零分", "正分"]
TABLES = ROOT / "tables"


def candidates():
    # 各网格中的第一个配置均为未调参参照。逻辑回归只在每折训练部分拟合标准化器。
    weights = [None, "balanced"]
    return {
        "多数类基线": (DummyClassifier(strategy="most_frequent"), {}),
        "逻辑回归": (
            Pipeline([("scale", StandardScaler()), ("lr", LogisticRegression(max_iter=2000))]),
            {"lr__C": [1, .001, .01, .1, 10, 100], "lr__class_weight": weights}),
        "决策树": (
            DecisionTreeClassifier(random_state=SEED),
            {"max_depth": [None, 3, 5, 8], "min_samples_leaf": [1, 10, 30],
             "ccp_alpha": [0, .001, .005], "class_weight": weights}),
        "随机森林": (
            RandomForestClassifier(random_state=SEED, n_jobs=1),
            {"n_estimators": [100, 200], "max_depth": [None, 6],
             "min_samples_leaf": [1, 8], "max_features": ["sqrt", .7],
             "class_weight": weights})
    }


def describe_params(params):
    return json.dumps({k.replace("lr__", ""): v for k, v in params.items()}, ensure_ascii=False)


class ModelEvaluator:
    def __init__(self, data):
        fields = ["ID", GROUP] + CHANNELS
        if not set(fields).issubset(data.columns) or data[fields].isna().any().any():
            raise ValueError("请检查 ID、渠道题项及三分类得分是否齐全。")
        if not data.ID.is_unique or set(data[GROUP]) != set(LABELS):
            raise ValueError("需保证每份问卷 ID 唯一，并采用 -1、0、1 三类得分。")
        df = data.set_index("ID")
        if not df[CHANNELS].isin(range(1, 6)).all().all():
            raise ValueError("渠道使用频率应为 1 至 5 的整数。")
        self.x, self.test_x, self.y, self.test_y = train_test_split(
            df[CHANNELS], df[GROUP], stratify=df[GROUP], test_size=.2, random_state=SEED)
        if not self.x.index.intersection(self.test_x.index).empty:
            raise ValueError("训练集与测试集问卷编号重叠。")
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
        self.folds = list(cv.split(self.x, self.y))
        self.models = {}
        self.split = pd.DataFrame([
            [name, len(y), *y.value_counts().reindex(LABELS).tolist()]
            for name, y in [("训练集", self.y), ("测试集", self.test_y)]],
            columns=["集合", "合计"] + CLASSES)

    def tune(self, jobs=4):
        """比较所有配置，只根据训练集五折平均宏 F1 选参和确定首选模型。"""
        records, grids = [], []
        with threadpool_limits(limits=1), parallel_backend("threading", n_jobs=jobs):
            for name, (estimator, grid) in candidates().items():
                search = GridSearchCV(estimator, grid, scoring="f1_macro", cv=self.folds,
                                      n_jobs=jobs, refit=True, error_score="raise",
                                      return_train_score=True)
                search.fit(self.x, self.y)
                self.models[name] = search.best_estimator_
                r, best = search.cv_results_, search.best_index_
                for i, params in enumerate(r["params"]):
                    grids.append([name, i+1, describe_params(params), i==best,
                                  r["mean_train_score"][i], r["mean_test_score"][i],
                                  r["std_test_score"][i],
                                  *[r[f"split{j}_test_score"][i] for j in range(5)]])
                records.append([name, len(r["params"]), r["mean_test_score"][0],
                                search.best_score_, r["std_test_score"][best],
                                r["mean_train_score"][best], describe_params(search.best_params_)])
                print(name, "完成", len(r["params"]), "组配置", flush=True)
        self.cv = pd.DataFrame(records, columns=["模型","配置数","原始CV","最优CV","折间标准差","折内训练F1","所选参数"])
        self.grid = pd.DataFrame(grids, columns=["模型","编号","参数","入选","折内训练F1","验证F1","折间标准差"]+
                                 [f"第{i}折" for i in range(1,6)])
        trainable = self.cv.iloc[1:]
        self.winner = trainable.loc[trainable["最优CV"].idxmax(),"模型"]
        return self.cv

    def evaluate(self):
        """全部模型确定后，再统一预测相同的留出问卷。"""
        if len(self.models) != 4:
            raise RuntimeError("请先完成训练集内的调参。")
        overall, detail, matrix = [], [], []
        for name, model in self.models.items():
            pred = model.predict(self.test_x)
            p, r, f, n = precision_recall_fscore_support(self.test_y, pred, labels=LABELS, zero_division=0)
            overall.append([name, accuracy_score(self.test_y, pred), p.mean(), r.mean(), f.mean()])
            cm = confusion_matrix(self.test_y, pred, labels=LABELS)
            for i, label in enumerate(CLASSES):
                detail.append([name, label, n[i], p[i], r[i], f[i]])
                matrix.append([name, label, *cm[i]])
        self.overall = pd.DataFrame(overall, columns=["模型","准确率","宏精确率","宏召回率","宏F1"])
        self.detail = pd.DataFrame(detail, columns=["模型","真实组别","人数","精确率","召回率","F1"])
        self.cm = pd.DataFrame(matrix, columns=["模型","真实组别"]+["预测"+c for c in CLASSES])
        return self.overall

    def export(self):
        for title, tab in [("11_分层划分",self.split),("12_五折调参",self.cv),
                           ("13_全部参数与折分数",self.grid),("14_测试集表现",self.overall),
                           ("15_各类指标",self.detail),("16_混淆矩阵",self.cm)]:
            save_csv(tab, TABLES / (title + ".csv"))


def main():
    experiment = ModelEvaluator(pd.read_csv(CLEAN))
    print(experiment.split.to_string(index=False))
    try:
        cv = experiment.tune()
    except PermissionError:
        print("当前环境不支持多线程，改为串行交叉验证。")
        cv = experiment.tune(jobs=1)
    print(cv.to_string(index=False))
    print("训练期首选", experiment.winner)
    print(experiment.evaluate().to_string(index=False))
    experiment.export()


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError) as exc:
        raise SystemExit(f"建模失败，请先检查输入数据。{exc}") from exc
