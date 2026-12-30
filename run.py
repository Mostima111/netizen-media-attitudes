"""执行 Python 预处理和探索性分析。添加 --models 可一并重建分类实验。"""
import argparse
from pathlib import Path

import figures as viz
from analysis import SurveyAnalyzer, audit_sample
from preprocess import (SurveyDataProcessor, save_csv,
                        ROOT, RAW, CLEAN, SCORE)

TABLES = ROOT / "tables"


def prepare(source=None):
    """核查通过后输出题项、分析表和核查记录。"""
    processor = SurveyDataProcessor(source)
    items, data, checks = processor.process()
    sample = audit_sample(items, data)
    if processor.source.suffix.lower() == ".sav":
        save_csv(items.astype("Int64"), RAW)
    save_csv(data, CLEAN)
    save_csv(checks, TABLES / "01_题项核查.csv")
    save_csv(sample, TABLES / "02_样本核查.csv")
    return data, checks, sample


def save_tables(scores, groups, tab, levels, corr, stats, profiles, shares):
    for title, table in [
        ("03_态度得分分布", scores), ("04_三组构成", groups),
        ("05_渠道统计与相关", tab), ("06_各频率的样本量和态度得分", levels),
        ("07_渠道间秩相关", corr.rename_axis("渠道").reset_index()),
        ("08_聚类数量比较", stats), ("09_分组渠道均值", profiles), ("10_分组态度构成", shares)
    ]:
        save_csv(table, TABLES / (title + ".csv"))


def run(source=None):
    data, checks, sample = prepare(source)
    print(f"预处理完成，{len(data):,} 份问卷，{len(data.columns)} 个字段。")
    a = SurveyAnalyzer(data)
    scores, groups = a.distribution()
    tab, levels, corr = a.channels()
    stats, profiles, shares = a.cluster()
    save_tables(scores, groups, tab, levels, corr, stats, profiles, shares)
    viz.configure()
    draw = [
        (viz.usage, tab), (viz.distribution, scores, groups),
        (viz.trends, levels, data[SCORE].mean()), (viz.contrast, tab),
        (viz.association, tab), (viz.channel_heatmap, corr), (viz.k_diagnostics, stats),
        (viz.cluster_centers, profiles), (viz.cluster_shares, shares)
    ]
    for i, (func, *args) in enumerate(draw, start=1):
        viz.save_plot(func(*args), i)
    print(f"已导出 {len(draw)} 张图，详见 figures 和 tables 文件夹。")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sav", type=Path, help="调查数据 .sav 的路径，不填时在 data 目录查找")
    parser.add_argument("--models", action="store_true", help="完成探索后，运行三分类实验并保存图表")
    args = parser.parse_args()
    try:
        run(args.sav)
        if args.models:
            import modeling
            import model_plots
            modeling.main()
            model_plots.draw()
    except (OSError, ValueError, ImportError, RuntimeError) as error:
        parser.exit(1, f"无法完成分析。{error}\n")
