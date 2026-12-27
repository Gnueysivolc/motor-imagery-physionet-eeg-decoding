"""Bundle a fully offline Plotly explorer, including fold data and the JS runtime."""

import json
from study import HERE, LABELS, COLORS, folder_arg, load
import pandas as pd
from plotly.offline import get_plotlyjs


def main(folder):
    data = {"labels": LABELS, "colors": COLORS}
    for name, frame in [
        ("rows", load(folder, "all")),
        ("aggregates", pd.read_csv(folder / "aggregate_results.csv")),
        ("folds", pd.read_csv(folder / "fold_results.csv")),
    ]:
        data[name] = json.loads(frame.to_json(orient="records", double_precision=14))
    page = (HERE / "dashboard.html").read_text()
    output = folder / "dashboard"
    output.mkdir(exist_ok=True)
    (output / "index.html").write_text(
        page.replace("/*PLOTLY*/", get_plotlyjs()).replace("/*STUDY*/", json.dumps(data)),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main(folder_arg())
