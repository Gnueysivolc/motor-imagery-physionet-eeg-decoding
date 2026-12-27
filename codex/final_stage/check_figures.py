"""Validate numerical plot inputs, rendered file sets and the local review links."""

import json
import re
import xml.etree.ElementTree as ET
from unittest.mock import patch

from design import ANATOMY, COUNT, ELECTRODES, OUT
from study import CROSS, METHODS, WITHIN
from verify import check, close
import charts
import numpy as np
import pandas as pd
from PIL import Image
from matplotlib.collections import PathCollection
from matplotlib.container import ErrorbarContainer


def main():
    people, summary, tests = charts.tables()
    summary = summary.sort_index()
    definitions = json.loads((OUT / "experiment_config.json").read_text())["experiments"]
    per_set = pd.read_csv(OUT / "random_population_means.csv").query("metric=='roc_auc'")
    ranks = pd.read_csv(OUT / "random_comparison.csv").query(
        "cohort=='validation' and metric=='roc_auc' and method=='leave_one_run_out'"
    )
    report = OUT / "reports/final_experiment_results.md"
    text = report.read_text()
    for relative in re.findall(r"\]\((.*?)\)", text):
        check((report.parent / relative).is_file(), f"Missing file {relative}")
    seen = []

    def verify(fig, name):
        seen.append(name)
        prefix = name[:2]
        path = OUT / "figures" / name
        check(name + ".preview.png" in text, "Missing report panel")
        svg = ET.parse(path.with_suffix(".svg"))
        svg_text = " ".join(svg.getroot().itertext())
        check(path.with_suffix(".pdf").read_bytes().startswith(b"%PDF"), "PDF header")
        for suffix, dpi in [(".png", 600), (".preview.png", 150)]:
            with Image.open(path.with_suffix(suffix)) as img:
                check(abs(img.info["dpi"][0] - dpi) < 1, "Incorrect resolution")
                img.verify()
        for i, ax in enumerate(fig.axes):
            points = [
                np.asarray(item.get_offsets())
                for item in ax.collections
                if isinstance(item, PathCollection)
            ]
            if prefix == "01":
                if i == 7:
                    continue
                model = [
                    "csp2_motor_3",
                    "csp2_motor_9",
                    "csp2_motor_15",
                    "csp2_motor_21",
                    "csp4_posterior_9",
                    "csp4_random_001",
                    "csp4_full_64",
                ][i]
                indices = [ELECTRODES.index(ch) for ch in definitions[model]["channels"]]
                close(points[0], fig.axes[0].collections[0].get_offsets())
                close(points[1], points[0][indices])
            elif prefix in ("02", "06"):
                method, metric = charts.PANELS[i]
                measure = ["test_" + metric]
                if prefix == "06":
                    metric = name[7:]
                    measure = [metric + "_gap"] if i % 2 else ["train_" + metric, "test_" + metric]
                scale = charts.SCALE[metric]
                containers = [c for c in ax.containers if isinstance(c, ErrorbarContainer)]
                for key, container in zip(measure, containers, strict=True):
                    expected = summary.loc[(2, method, key), :].loc[COUNT]
                    close(container.lines[0].get_xdata(), [3, 9, 15, 21, 64])
                    close(container.lines[0].get_ydata(), expected["mean"] * scale)
                    close(
                        np.array(container.lines[2][0].get_segments())[:, :, 1],
                        expected[["ci_low", "ci_high"]] * scale,
                    )
                if prefix == "02":
                    matrix = charts.matrix(people, 2, method, measure[0])
                    for j, model in enumerate(COUNT):
                        close(points[j][:, 1], matrix[model] * scale)
            elif prefix in ("03", "05"):
                m, k = charts.PANELS[i]
                measure = "test_" + k
                scores = charts.matrix(people, 4, m, measure) * charts.SCALE[k]
                if prefix == "03":
                    close(
                        sorted(map(tuple, np.vstack(points))),
                        sorted(map(tuple, scores[["random_9", "motor_9"]].values)),
                    )
                    wins = (scores.motor_9 > scores.random_9).sum()
                    check(f"{wins} higher" in svg_text, "Missing paired count")
                else:
                    for j, model in enumerate(ANATOMY):
                        close(points[j][:, 1], scores[model])
                        st = summary.loc[4, m, measure, model]
                        close(
                            ax.collections[j * 3 + 2].get_segments()[0][:, 1],
                            np.array([st.ci_low, st.ci_high]) * charts.SCALE[k],
                        )
            elif prefix == "04":
                method = list(METHODS)[i]
                bins = np.linspace(*ax.get_xlim(), 24)
                close(
                    [b.get_height() for b in ax.patches],
                    np.histogram(per_set[per_set.method == method]["mean"], bins=bins)[0],
                )
                for j, model in enumerate(["motor_9", "posterior_9", "full_64"]):
                    close(
                        ax.lines[2 * j].get_xdata()[0],
                        summary.loc[4, method, "test_roc_auc", model]["mean"],
                    )
            elif prefix == "07":
                if i == 0:
                    close(
                        [b.get_height() for b in ax.patches],
                        np.histogram(ranks.percentile, bins=np.arange(0, 101, 10))[0],
                    )
                else:
                    ids = [t.get_text() for t in ax.get_yticklabels()]
                    close(points[0][:, 0], ranks.set_index("subject").loc[ids].percentile)
                    close(points[0][:, 0], np.array_split(np.sort(ranks.percentile)[::-1], 2)[i - 1])
            elif prefix == "08":
                metric = "test_accuracy" if i % 2 else "test_roc_auc"
                comp = 4 if i < 2 else 2
                t = tests[(tests.components == comp) & (tests.measure == metric)]
                for j, (_, r) in enumerate(t[t.method == CROSS].iterrows()):
                    for idx, method in enumerate([CROSS, WITHIN]):
                        row = t[
                            (t.method == method) & (t["first"] == r["first"]) & (t.second == r.second)
                        ].iloc[0]
                        line = 4 * j + 2 * idx
                        close(ax.lines[line].get_xdata(), [row.ci_low, row.ci_high])
                        close(ax.lines[line + 1].get_xdata()[0], row["mean"])
                        d = 2 if i % 2 else 3
                        check(f"{row['mean']:+.{d}f}" in svg_text, "Forest label mismatch")
        charts.plt.close(fig)

    with patch.object(charts, "save", verify):
        charts.main()
    check(len(set(seen)) == 9, "Incomplete figure inventory")
    for r in tests[tests.primary].itertuples():
        for value in [
            f"{r.mean:+.4f}",
            f"{r.ci_low:+.4f}",
            f"{r.ci_high:+.4f}",
            f"{r.p_raw:.5f}",
            f"{r.crossed_low:+.4f}",
            f"{r.crossed_high:+.4f}",
        ]:
            check(value in text, "Primary result missing from review")
    print(
        "Verified all nine layouts and 36 exports, underlying scores, review links and primary estimates."
    )


if __name__ == "__main__":
    main()
