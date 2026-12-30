"""从 2021 年调查原题重建分析表。"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
RAW = DATA / "原始题项.csv"
CLEAN = DATA / "信息获取渠道与政治态度.csv"
Q6 = [f"Q6_R{i}" for i in range(3, 14)]
Q10 = [f"Q10_R{i}" for i in range(3, 8)]
CORE = Q6 + Q10
EXTRA = ["Q40", "Q42", "Q41", "Q3", "Q5", "Q2"]
ITEMS = CORE + EXTRA
CHANNELS = [f"channel_{i}" for i in range(1, 12)]
SCORE, GROUP = "political_attitude0", "political_attitude"
RANGES = {q: 5 for q in ITEMS}
RANGES.update(Q40=2, Q41=3, Q42=7, Q2=10)
NAMES = [
    "国内门户网站", "纸质报刊", "国内电视广播", "微信", "个人及非政府微博",
    "西方媒体", "手机新闻客户端", "专业论坛", "短视频", "弹幕视频", "境外及港台中文媒体"
]
CHANNEL_NAMES = dict(zip(CHANNELS, NAMES))


def save_csv(table, target):
    """Excel 可直接识别中文。空白表示原问卷缺失，不填成 0。"""
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(target, index=False, encoding="utf-8-sig")


def choose_input(path=None):
    """显式路径优先。未指定时优先读取 data 下唯一的 .sav。"""
    if path is not None:
        return Path(path).expanduser()
    savs = list(DATA.glob("*.sav"))
    if len(savs) > 1:
        raise ValueError("data 中有多个 .sav，请用 --sav 指定文件。")
    if savs:
        return savs[0]
    if RAW.is_file():
        return RAW
    raise FileNotFoundError(
        "请按 README 的数据来源链接下载公开版，将解压后的 .sav 文件放在 data 目录，"
        "或使用 python run.py --sav 实际路径 指定文件。"
    )


class SurveyDataProcessor:
    """只读取用到的题项，并保留原表行序。"""

    def __init__(self, source=None):
        self.source = choose_input(source)
        self.crosscheck = None

    def read_items(self):
        path = self.source
        if not path.is_file():
            raise FileNotFoundError(f"找不到问卷文件 {path}，请检查输入路径。")
        if path.suffix.lower() == ".sav":
            try:
                import pyreadstat
            except ImportError as exc:
                raise ImportError("读取 .sav 请先安装 pyreadstat，再运行预处理。") from exc
            # 原库内的同向计分列只用于核验，不作为计算输入。
            check_cols = [c + "a" for c in Q10]
            df, _ = pyreadstat.read_sav(str(path), usecols=ITEMS + check_cols,
                                        apply_value_formats=False)
            if set(check_cols).issubset(df.columns):
                self.crosscheck = df[check_cols].to_numpy()
        elif path.suffix.lower() == ".csv":
            df = pd.read_csv(path, encoding="utf-8-sig")
        else:
            raise ValueError("请提供原始 .sav 或含原题字段的 CSV。")
        missing = set(ITEMS).difference(df.columns)
        if missing:
            raise ValueError("问卷缺少字段 " + ", ".join(sorted(missing)))
        if df.empty:
            raise ValueError("输入文件没有答卷。")
        try:
            return df[ITEMS].apply(pd.to_numeric, errors="raise")
        except (TypeError, ValueError) as exc:
            raise ValueError("原题需为数值编码，请检查非数字文本。") from exc

    @staticmethod
    def audit(items):
        """题号、缺失和越界分别核查。遇到异常不自动删行。"""
        checks = []
        for col in ITEMS:
            s = items[col]
            invalid = s.notna() & ~s.isin(range(1, RANGES[col] + 1))
            checks.append([col, "核心" if col in CORE else "辅助", f"1 至 {RANGES[col]}",
                           len(s), s.notna().sum(), s.isna().sum(), invalid.sum()])
        report = pd.DataFrame(checks, columns=[
            "题号", "用途", "允许整数", "总行数", "有效非空数", "缺失数", "非法值数"])
        bad = report.loc[report["非法值数"] > 0, "题号"]
        if len(bad):
            raise ValueError("以下题项有超范围或非整数值，请核对原表 " + ", ".join(bad))
        core_missing = items[CORE].isna().any(axis=1).sum()
        if core_missing:
            raise ValueError(f"有 {core_missing} 份答卷缺少核心题项，请先核实，未自动删行或填补。")
        return report

    def transform(self, items):
        # Q10 中第 1、3、5 项反向，第 2、4 项正向，先在整数上求和。
        directions = pd.Series([-1, 1, -1, 1, -1], index=Q10)
        answers = (items[Q10] - 3).mul(directions, axis="columns")
        if self.crosscheck is not None and not np.array_equal(answers.to_numpy(), self.crosscheck):
            raise ValueError("Q10 五项重新计分与原库的同向计分列不一致。")
        total = answers.sum(axis=1)
        result = items[Q6].astype(int).copy()
        result.columns = CHANNELS
        result.insert(0, "ID", np.arange(1, len(items) + 1))
        result[GROUP] = np.sign(total).astype(int)
        result[SCORE] = total / len(Q10)

        # 重编码性别、学历与政治面貌，其余直接沿用问卷选项。缺失值保持缺失。
        result["gender"] = items["Q40"].map({1: 1, 2: 0})
        result["education"] = items["Q42"].map({1: 1, 2: 1, 3: 2, 4: 3, 5: 4, 6: 5, 7: 5})
        result["affiliation"] = items["Q41"].map({1: 0, 2: 1, 3: 0})
        for name, q in {"interest": "Q3", "cognition": "Q5", "age": "Q2"}.items():
            result[name] = items[q]
        for c in ["gender", "education", "affiliation", "interest", "cognition", "age"]:
            result[c] = result[c].astype("Int64")
        return result

    def process(self):
        items = self.read_items()
        audit = self.audit(items)
        data = self.transform(items)
        return items, data, audit
