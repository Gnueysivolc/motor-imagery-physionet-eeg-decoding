"""Build the offline electrode explorer alongside the unmodified five-model dashboard."""

import json
from design import ANATOMY, CODE, COUNT, LAYOUTS, OUT, PROJECT, RANDOM
from charts import COLORS, LABEL
from study import pd
from plotly.offline import get_plotlyjs


def main():
    saved = json.loads((OUT / "experiment_config.json").read_text())
    definitions = saved["random_sets"]
    data = dict(
        sets=definitions,
        layouts=LAYOUTS,
        colors=COLORS,
        labels=LABEL,
        models={4: ANATOMY, 2: COUNT},
        random=RANDOM,
    )
    for name, filename in [
        ("rows", "participant_means"),
        ("stats", "population_results"),
        ("ranks", "random_comparison"),
    ]:
        frame = pd.read_csv(OUT / f"{filename}.csv")
        data[name] = json.loads(frame.to_json(orient="records", double_precision=14))
    # Store random scores in montage ID order, with one array per person and metric.
    raw = pd.read_csv(OUT / "random_montage_performance.csv")
    data["draws"] = {}
    for (method, subject), rows in raw.groupby(["method", "subject"]):
        ordered = rows.set_index("montage").loc[RANDOM]
        data["draws"][method + subject] = {
            key: ordered[key].round(13).tolist()
            for key in ["train_accuracy", "test_accuracy", "train_roc_auc", "test_roc_auc"]
        }
    template = (CODE / "explorer.html").read_text()
    previous = (PROJECT / "dashboard.html").read_text()
    css = previous.split("<style>")[1].split("</style>")[0]
    page = (
        template.replace("/*THEME*/", css)
        .replace("/*DATA*/", json.dumps(data))
        .replace("/*PLOTLY*/", get_plotlyjs())
    )
    dest = OUT / "dashboard"
    dest.mkdir(exist_ok=True)
    (dest / "index.html").write_text(page, encoding="utf-8")


if __name__ == "__main__":
    main()
