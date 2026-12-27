"""Compare plotted coordinates with the CSVs, without overwriting the exports."""

from study import CROSS, WITHIN, METRICS, NAMES, folder_arg, load, wide, METHODS
from unittest.mock import patch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.collections import PathCollection

from verify import close, check
import visualization as viz


def audit(folder):
    data = load(folder)
    results = pd.read_csv(folder / "statistical_tests.csv").query("cohort=='validation'")
    summary = pd.read_csv(folder / "aggregate_results.csv").query("cohort=='validation'")
    pred = pd.read_csv(folder / "predictions.csv")
    pred = pred[pred.subject.isin(data.subject)]
    order = wide(data, CROSS, "test_roc_auc").baseline.sort_values(ascending=False, kind="stable").index
    inspected = []

    def inspect(fig, root, number, suffix=""):
        for i, ax in enumerate(fig.axes):
            if ax.get_label() == "<colorbar>" or (number in [7, 8] and i == 4):
                continue
            k = ("accuracy" if "accuracy" in suffix else "roc_auc") if suffix else METRICS[i % 2]
            method = [WITHIN, CROSS][i // 2 % 2]
            if number == 0:
                method, k = CROSS, "roc_auc"
            if number == 8:
                method = [WITHIN, CROSS][i % 2]
            scale = 100 if k == "accuracy" else 1
            score = wide(data, method, "test_" + k) * scale
            dots = [np.asarray(c.get_offsets()) for c in ax.collections if isinstance(c, PathCollection)]
            part = [2, 3, 4, 5][i] if number == 0 else number
            if part == 1:
                check(len(dots[0]) == 64, "Template count")
                if i:
                    check(
                        {t.get_text() for t in ax.texts if t.get_text()}
                        == set("FC3 FCz FC4 C3 Cz C4 CP3 CPz CP4".split()),
                        "Labels",
                    )
                    close(dots[0], fig.axes[0].collections[0].get_offsets())
            elif part == 2:
                for j, name in enumerate(NAMES):
                    close(dots[j][:, 1], score[name])
                    close(ax.lines[2 * j + 2].get_ydata()[0], score[name].mean())
                    close(ax.lines[2 * j + 1].get_ydata()[0], score[name].median())
                    close(
                        [ax.patches[j].get_y(), ax.patches[j].get_height()],
                        [
                            score[name].quantile(0.25),
                            score[name].quantile(0.75) - score[name].quantile(0.25),
                        ],
                    )
                    stat = summary[
                        (summary.method == method)
                        & (summary.experiment == name)
                        & (summary.measure == "test_" + k)
                    ].iloc[0]
                    close(
                        ax.collections[j * 3 + 2].get_segments()[0][:, 1],
                        np.array([stat.ci_low, stat.ci_high]) * scale,
                    )
            elif part == 3:
                close(
                    sorted(map(tuple, np.vstack(dots))),
                    sorted(map(tuple, score[["baseline", "motor_9"]].values)),
                )
            elif part == 4:
                d = (score.motor_9 - score.baseline).values
                close(dots[0][:, 0], d)
                close(dots[1][0, 0], d.mean())
                close(dots[2][0, 0], np.median(d))
                bars = ax.containers[0]
                close(
                    [b.get_height() for b in bars],
                    np.histogram(np.round(d, 12), bins=np.linspace(*ax.get_xlim(), 23))[0],
                )
                r = results.query(
                    "method==@method and metric==@k and experiment=='motor_9' and family in ['primary','score']"
                ).iloc[0]
                close(ax.collections[1].get_segments()[0][:, 0], [r.ci_low, r.ci_high])
            elif part == 5:
                for j, name in enumerate(NAMES):
                    train = wide(data, method, "train_" + k)[name] * scale
                    if i % 2:
                        close(dots[j][:, 1 if number == 0 else 0], train - score[name])
                    else:
                        close(ax.lines[3 * j].get_xdata(), [score[name].mean(), train.mean()])
            elif part == 6 or (part == 9 and i == 5):
                family = ["primary", "score"] if part == 6 else ["method"]
                m = method if part == 6 else "cross_minus_within"
                rows = results[
                    results.family.isin(family) & (results.metric == k) & (results.method == m)
                ].set_index("experiment")
                for j, name in enumerate(NAMES[1:] if part == 6 else NAMES):
                    r = rows.loc[name]
                    pos = 2 * j + int(part == 9)
                    close(ax.lines[pos].get_xdata(), [r.ci_low, r.ci_high])
                    close(ax.lines[pos + 1].get_xdata()[0], r["mean"])
            elif part == 7:
                name = NAMES[i % 2]
                subset = pred[(pred.experiment == name) & (pred.method == method)]
                # Independently average each person's recall for each hand.
                recall = subset.groupby(["actual", "subject"]).correct.mean().groupby(level=0).mean()
                close(
                    ax.images[0].get_array(),
                    [[recall.left, 1 - recall.left], [1 - recall.right, recall.right]],
                )
            elif part == 8:
                ids = np.array_split(order.to_numpy(), 2)[i // 2]
                matrix = score.loc[ids]
                if "difference" in suffix:
                    matrix = matrix.sub(matrix.baseline, axis=0).iloc[:, 1:]
                close(ax.images[0].get_array(), matrix.values)
                check([t.get_text() for t in ax.get_yticklabels()] == ids.tolist(), "Heatmap IDs")
            elif part == 9:
                close(
                    dots[0],
                    np.column_stack([wide(data, m, "test_" + k)[NAMES[i]] * scale for m in METHODS]),
                )
            elif part == 10:
                matrix = wide(data, CROSS, "test_" + k)
                changes = (matrix.motor_9 - matrix.baseline) * scale
                ids = [t.get_text() for t in ax.get_yticklabels()]
                close([line.get_xdata()[0] for line in ax.lines[2::2]], changes.loc[ids])
                close(changes.loc[ids], np.array_split(np.sort(changes.values)[::-1], 2)[i])
        inspected.append((number, suffix))
        plt.close(fig)

    with patch.object(viz, "save", inspect):
        viz.main(folder)
    check(len(set(inspected)) == 17, "Unexpected figure inventory")
    print("Numerical plot checks passed for all 17 figures")


if __name__ == "__main__":
    audit(folder_arg())
