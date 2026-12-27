"""Render all scientific figures from a saved cohort and its statistical tables."""

import json
from itertools import product
from string import ascii_uppercase

from study import CROSS, COLORS, LABELS, METHODS, METRICS, NAMES, confusion, folder_arg, load, wide
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import mne
import numpy as np
import pandas as pd
import seaborn as sns

INK, MUTED, GRID = "#172B40", "#465B70", "#DCE4EB"
BLUE, ORANGE = COLORS["motor_9"], "#C6570A"
SCALE = {"accuracy": 100, "roc_auc": 1}
UNIT = {"accuracy": "Accuracy (%)", "roc_auc": "ROC-AUC"}
DELTA = {"accuracy": "Accuracy change (percentage points)", "roc_auc": "ROC-AUC change"}
FOLDERS = [
    "overview",
    "electrode_layout",
    "classification_performance",
    "paired_comparisons",
    "improvement_distribution",
    "overfitting",
    "forest_plots",
    "confusion_matrices",
    "participant_heatmaps",
    "validation_comparison",
    "participant_improvement",
]
DIVERGING = LinearSegmentedColormap.from_list("change", [ORANGE, "#fffdfa", BLUE])
SEQUENTIAL = LinearSegmentedColormap.from_list("scores", ["#F6FAFD", "#97CFE6", "#006BA6", "#002B51"])


def theme():
    sns.set_theme(style="white", font="DejaVu Sans")
    plt.rcParams.update(
        {
            "font.size": 9,
            "text.color": INK,
            "axes.labelcolor": INK,
            "axes.edgecolor": "#92A2B0",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.7,
            "axes.labelsize": 9,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "xtick.major.pad": 3,
            "ytick.major.pad": 3,
            "lines.linewidth": 1.25,
            "legend.fontsize": 8,
            "legend.frameon": False,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
            "grid.color": GRID,
            "grid.linewidth": 0.55,
            "axes.axisbelow": True,
        }
    )


def canvas(shape, size, title, subtitle, *, bottom=0.12, top=None, left=0.085, w=0.26, h=0.42):
    fig, axes = plt.subplots(*shape, figsize=size, squeeze=False)
    height = size[1]
    fig.subplots_adjust(
        top=top or 1 - 1.13 / height, bottom=bottom, left=left, right=0.965, wspace=w, hspace=h
    )
    fig.text(0.047, 1 - 0.32 / height, title, weight="bold", size=15, va="center")
    fig.text(0.047, 1 - 0.62 / height, subtitle, size=9, color=MUTED, va="center")
    return fig, axes


def panel(ax, i, title):
    ax.set_title(f"{ascii_uppercase[i]}    {title}", loc="left", pad=10)


def note(fig, text):
    fig.text(0.047, 0.19 / fig.get_figheight(), text, size=8, color=MUTED, va="center")


def save(fig, root, i, suffix=""):
    name = FOLDERS[i]
    dest = root / name
    dest.mkdir(parents=True, exist_ok=True)
    path = dest / f"{i:02}_{name}{suffix}"
    fig.canvas.draw()
    # Check the canvas bounds before exporting the same layout at four resolutions.
    bbox = fig.get_tightbbox(fig.canvas.get_renderer())
    if min(bbox.x0, bbox.y0, fig.get_figwidth() - bbox.x1, fig.get_figheight() - bbox.y1) < -0.01:
        print("Inspect bounds", path.name, bbox.bounds)
    for ext in ["svg", "pdf", "png", "preview.png"]:
        fig.savefig(f"{path}.{ext}", dpi=600 if ext == "png" else 150, facecolor="white")
    plt.close(fig)
    print("Rendered", path.name, flush=True)


def layout(root, config):
    names = config["channels"]
    selected = config["experiments"]["motor_9"]["channels"]
    info = mne.create_info(names, config["sfreq"], "eeg")
    info.set_montage(mne.channels.make_standard_montage("fsaverage_1005"))
    fig, axes = canvas(
        (1, 2),
        (9, 5.4),
        "Electrode selection for imagined hand movements",
        "MNE fsaverage_1005 template   /   Superior view, nose toward the top",
        left=0.04,
        w=0.1,
    )
    for i, ax in enumerate(axes.flat):
        mne.viz.plot_sensors(
            info,
            kind="topomap",
            axes=ax,
            show=False,
            sphere=(0.0, 0.0, 0.0, 0.108),
            pointsize=22,
            linewidth=0.4,
        )
        points = ax.collections[0]
        xy = points.get_offsets()
        points.set_facecolor(COLORS["baseline"] if not i else "#D6DEE5")
        points.set_edgecolor("white")
        for name, (x, y) in zip(names, xy, strict=True):
            if i and name in selected:
                ax.scatter(x, y, s=72, color=BLUE, edgecolor="white", zorder=5)
                ax.annotate(
                    name,
                    (x, y),
                    xytext=(0, 6),
                    textcoords="offset points",
                    ha="center",
                    fontsize=8,
                    weight="bold",
                    color=BLUE,
                    zorder=6,
                    bbox=dict(facecolor="white", edgecolor="none", pad=0.4),
                )
        panel(ax, i, ["All 64 electrodes", "Nine sensorimotor electrodes"][i])
    note(
        fig,
        "Positions are template coordinates. The classifier uses recorded voltages and channel names.",
    )
    save(fig, root, 1)


def score_plot(ax, scores, metric, aggregation):
    scale = SCALE[metric]
    rng = np.random.default_rng(42)
    ax.grid(axis="y")
    ax.axhline(0.5 * scale, ls="--", color=MUTED, lw=1)
    for j, name in enumerate(NAMES):
        values = scores[name].values * scale
        c = COLORS[name]
        if np.ptp(values) > 0:
            violin = ax.violinplot(values, positions=[j], widths=0.81, showextrema=False)
            violin["bodies"][0].set(facecolor=c, edgecolor=c, alpha=0.22)
        ax.scatter(j + rng.uniform(-0.29, 0.29, len(values)), values, s=8, color=c, alpha=0.55, lw=0)
        q1, median, q3 = np.quantile(values, [0.25, 0.5, 0.75])
        ax.bar(
            j - 0.07, q3 - q1, bottom=q1, width=0.13, edgecolor=INK, facecolor="white", lw=0.9, zorder=4
        )
        ax.plot([j - 0.135, j - 0.005], [median] * 2, color=INK, zorder=5)
        agg = aggregation.loc[name]
        ax.vlines(j + 0.12, agg.ci_low * scale, agg.ci_high * scale, colors=INK, lw=1.7, zorder=6)
        ax.plot(j + 0.12, agg["mean"] * scale, "D", ms=4.4, color=INK, mec="white", mew=0.5, zorder=6)
    ax.set(
        xticks=range(5),
        xticklabels=list(LABELS.values()),
        ylabel=UNIT[metric],
        ylim=(-0.02 * scale, 1.04 * scale),
        xlim=(-0.54, 4.54),
    )


def identity(ax, scale, xname, yname):
    ax.set(
        xlim=(-0.02 * scale, 1.04 * scale),
        ylim=(-0.02 * scale, 1.04 * scale),
        xlabel=xname,
        ylabel=yname,
        aspect="equal",
        xticks=np.linspace(0, scale, 6),
        yticks=np.linspace(0, scale, 6),
    )
    ax.grid()
    ax.plot([0, scale], [0, scale], "--", lw=1, color=MUTED)


def scatter(ax, scores, metric):
    x, y = scores.baseline, scores.motor_9
    scale = SCALE[metric]
    identity(ax, scale, "Baseline  ·  " + UNIT[metric], "Motor 9  ·  " + UNIT[metric])
    delta = (y - x).round(12)
    for mask, color, marker, label in [
        (delta > 0, BLUE, "o", "Improved"),
        (delta == 0, INK, "D", "Tied"),
        (delta < 0, ORANGE, "^", "Worse"),
    ]:
        ax.scatter(
            x[mask] * scale,
            y[mask] * scale,
            s=22,
            color=color,
            marker=marker,
            label=label,
            alpha=0.72,
            linewidth=0.4,
            edgecolor="white",
        )
    ax.text(
        0.04,
        0.95,
        f"{(delta > 0).mean():.1%} improved",
        va="top",
        transform=ax.transAxes,
        weight="bold",
        size=8.5,
        color=BLUE,
    )


def histogram(ax, scores, metric, stats, limit):
    values = ((scores.motor_9 - scores.baseline) * SCALE[metric]).round(12)
    ax.axvspan(-limit, 0, color=ORANGE, alpha=0.055)
    ax.axvspan(0, limit, color=BLUE, alpha=0.055)
    edges = np.linspace(-limit, limit, 23)
    counts, _, bars = ax.hist(values, bins=edges, edgecolor="white", lw=0.7)
    # Ties share the first nonnegative bin. Mark their share separately.
    ties = (values == 0).sum()
    if ties:
        ax.bar(
            0,
            ties,
            width=edges[1] - edges[0],
            align="edge",
            color=COLORS["baseline"],
            edgecolor="white",
            lw=0.7,
            zorder=1.5,
        )
    for bar in bars:
        bar.set_facecolor(ORANGE if bar.get_x() < -1e-10 else BLUE)
        bar.set_alpha(0.78)
    height = counts.max()
    ax.axvline(0, color=INK, lw=1, ls="--")
    ax.scatter(
        values,
        np.random.default_rng(42).uniform(-0.15, -0.055, len(values)) * height,
        color=INK,
        marker="|",
        s=11,
        alpha=0.5,
        lw=0.7,
    )
    ax.hlines(1.12 * height, stats.ci_low, stats.ci_high, color=INK, lw=2)
    ax.scatter(stats["mean"], 1.12 * height, marker="D", s=21, color=INK)
    ax.scatter(stats["median"], 1.025 * height, marker="v", s=27, color=INK)
    ax.text(
        0.025,
        0.94,
        f"{stats.improved_pct:.1f}% improved",
        transform=ax.transAxes,
        va="top",
        weight="bold",
        size=8.5,
    )
    ax.set(
        xlim=(-limit, limit),
        ylim=(-0.2 * height, 1.45 * height),
        xlabel=DELTA[metric],
        ylabel="Participants",
    )
    ax.set_yticks([v for v in ax.get_yticks() if 0 <= v <= 1.4 * height and v.is_integer()])


def forest(ax, rows, metric):
    names = NAMES[1:]
    precision = 2 if metric == "accuracy" else 4
    bound = 5 if metric == "accuracy" else 0.075
    bound = max(bound, 1.1 * max(abs(rows.ci_low).max(), abs(rows.ci_high).max()))
    ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(4))
    for j, name in enumerate(names):
        r = rows.loc[name]
        ax.plot([r.ci_low, r.ci_high], [j, j], color=COLORS[name], lw=2.1)
        ax.plot(r["mean"], j, "o", color=COLORS[name], ms=6, mec="white", mew=0.6)
        label = f"{r['mean']:+.{precision}f}   [{r.ci_low:+.{precision}f}, {r.ci_high:+.{precision}f}]"
        ax.text(1.03, j, label, transform=ax.get_yaxis_transform(), va="center", size=8)
    ax.axvline(0, ls="--", color=MUTED, lw=1)
    ax.set(
        yticks=range(4),
        yticklabels=[LABELS[n] for n in names],
        xlabel=DELTA[metric],
        xlim=(-bound, bound),
        ylim=(3.55, -0.55),
    )
    ax.grid(axis="x")


def performance(root, data, agg, tests, header):
    matrices = {(m, k): wide(data, m, "test_" + k) for m, k in product(METHODS, METRICS)}
    limits = {}
    for k in METRICS:
        maximum = max((matrices[m, k].motor_9 - matrices[m, k].baseline).abs().max() for m in METHODS)
        limits[k] = np.ceil(maximum * 10 + 0.1) / 10 * SCALE[k]
    titles = [
        "Test performance across participants",
        "Paired test scores for Baseline and Motor 9",
        "Individual changes with nine electrodes",
        "Mean changes relative to Baseline",
    ]
    notes = [
        "Dots show individuals. Boxes show the middle 50% and median. Diamonds show the mean with 95% bootstrap CI. Dashed line at chance.",
        "Each point is one participant. The diagonal marks equal scores. Coincident observations can overlap.",
        "Motor 9 minus Baseline. Ticks show individuals. Diamonds show means with 95% bootstrap CI. Triangles show medians.",
        "Points and labels show mean paired differences with 95% bootstrap intervals. Positive values favor the named configuration.",
    ]
    for idx, i in enumerate([2, 3, 4, 6]):
        size = {2: (10, 7.8), 3: (8.6, 8.75), 4: (10, 7.8), 6: (12, 6.3)}[i]
        fig, axes = canvas(
            (2, 2),
            size,
            titles[idx],
            header,
            bottom=0.15 if i == 3 else 0.13,
            h=0.44 if i != 6 else 0.63,
        )
        if i == 6:
            fig.subplots_adjust(left=0.1, right=0.79, wspace=1.72)
        for j, ((m, k), matrix) in enumerate(matrices.items()):
            ax = axes.flat[j]
            label = METHODS[m] + "   /   " + ("accuracy" if k == "accuracy" else "ROC-AUC")
            rows = tests[
                (tests.method == m) & (tests.metric == k) & tests.family.isin(["primary", "score"])
            ].set_index("experiment")
            if i == 2:
                subset = agg[(agg.method == m) & (agg.measure == "test_" + k)].set_index("experiment")
                score_plot(ax, matrix, k, subset)
                if k == "accuracy":
                    majority = data[data.method == m].majority_accuracy.mean()
                    ax.text(
                        0.985,
                        0.05,
                        f"Training majority  {majority:.1%}",
                        transform=ax.transAxes,
                        ha="right",
                        size=8,
                        color=MUTED,
                    )
            elif i == 3:
                scatter(ax, matrix, k)
            elif i == 4:
                histogram(ax, matrix, k, rows.loc["motor_9"], limits[k])
            else:
                forest(ax, rows, k)
            panel(ax, j, label)
        if i == 3:
            fig.legend(
                *axes[0, 0].get_legend_handles_labels(),
                ncol=3,
                loc="lower center",
                bbox_to_anchor=(0.5, 0.044),
            )
        note(fig, notes[idx])
        save(fig, root, i)


def overfitting(root, data, header, k):
    scale = SCALE[k]
    fig, axes = canvas(
        (2, 2),
        (10.7, 7.5),
        "Training and test performance   /   " + UNIT[k],
        header,
        left=0.105,
        w=0.32,
        bottom=0.14,
    )
    for i, m in enumerate(METHODS):
        a, b = axes[i]
        panel(a, i * 2, METHODS[m] + "   /   cohort means")
        panel(b, i * 2 + 1, METHODS[m] + "   /   individual gaps")
        train = wide(data, m, "train_" + k) * scale
        test = wide(data, m, "test_" + k) * scale
        gaps = train - test
        for j, name in enumerate(NAMES):
            color = COLORS[name]
            x, y = test[name].mean(), train[name].mean()
            a.plot([x, y], [j, j], lw=2.4, color=color)
            a.plot(x, j, "o", mfc=color, mec=INK, mew=0.55, ms=7)
            a.plot(y, j, "o", mfc="white", mec=color, mew=1.6, ms=7)
            rng = np.random.default_rng(42 + j)
            b.scatter(
                gaps[name], j + rng.uniform(-0.22, 0.22, len(gaps)), s=10, color=color, alpha=0.55, lw=0
            )
            b.plot(gaps[name].mean(), j, "D", ms=5, mec="white", mew=0.5, color=INK)
        for ax in [a, b]:
            ax.set(yticks=range(5), yticklabels=list(LABELS.values()), ylim=(4.55, -0.55))
            ax.grid(axis="x")
        a.set(xlim=(0, 1.04 * scale), xlabel=UNIT[k])
        b.axvline(0, ls="--", color=MUTED, lw=1)
        b.set(
            xlim=(-0.1 * scale, 0.85 * scale),
            xlabel="Training − test " + ("(percentage points)" if scale == 100 else "(ROC-AUC)"),
        )
    note(
        fig,
        "Open circles show training means. Filled circles show test means. Each small dot is one participant. Dark diamonds show mean gaps.",
    )
    save(fig, root, 5, "_" + k)


def matrices(root, folder, data, header):
    cm = confusion(folder, data.subject.unique())
    fig, axes = canvas(
        (2, 2), (7.5, 8.3), "Hand classification errors", header, bottom=0.14, h=0.6, left=0.1
    )
    fig.subplots_adjust(right=0.86)
    for j, (m, name) in enumerate(product(METHODS, NAMES[:2])):
        ax = axes.flat[j]
        v = cm.loc[(m, name)].loc[["left", "right"]].values
        image = ax.imshow(v, cmap=SEQUENTIAL, vmin=0, vmax=1)
        ax.set(
            xticks=[0, 1],
            yticks=[0, 1],
            xticklabels=["Left", "Right"],
            yticklabels=["Left", "Right"],
            xlabel="Predicted hand",
            ylabel="Actual hand",
        )
        for r, c in np.ndindex(2, 2):
            ax.text(
                c,
                r,
                f"{v[r, c]:.1%}",
                ha="center",
                va="center",
                weight="bold",
                color="white" if v[r, c] > 0.52 else INK,
                size=13,
            )
        ax.spines[:].set_visible(False)
        panel(ax, j, METHODS[m] + "   /   " + LABELS[name])
    fig.colorbar(
        image,
        cax=fig.add_axes([0.895, 0.26, 0.017, 0.49]),
        format=matplotlib.ticker.PercentFormatter(xmax=1),
    )
    note(
        fig,
        "Each row sums to 100%. Rows were normalized per person before averaging held-out predictions.",
    )
    save(fig, root, 7)


def heatmaps(root, data, header, k):
    # Lock the row order to baseline cross-run AUC in all four maps.
    order = wide(data, CROSS, "test_roc_auc").baseline.sort_values(ascending=False, kind="stable").index
    halves = np.array_split(order.to_numpy(), 2)
    scale = SCALE[k]
    values = {m: wide(data, m, "test_" + k).loc[order] * scale for m in METHODS}
    for diff in [False, True]:
        title = ("Change from Baseline" if diff else "Individual test scores") + "   /   " + UNIT[k]
        if diff and k == "accuracy":
            title = "Change from Baseline   /   Accuracy (percentage points)"
        fig, axes = canvas(
            (1, 4),
            (11.5, max(7.5, len(order) * 0.103 + 2)),
            title,
            header + "   /   Ordered by decreasing cross-run Baseline ROC-AUC",
            bottom=0.14,
            left=0.065,
            w=0.29,
        )
        limit = max(abs(v.sub(v.baseline, axis=0)).max().max() for v in values.values())
        limit = max(0.1 * scale, np.ceil(limit / scale * 10) / 10 * scale)
        for j, (ids, m) in enumerate(product(halves, METHODS)):
            v = values[m].loc[ids]
            if diff:
                v = v.sub(v.baseline, axis=0).drop(columns="baseline")
            ax = axes.flat[j]
            im = ax.imshow(
                v.values,
                vmin=-limit if diff else 0,
                vmax=limit if diff else scale,
                cmap=DIVERGING if diff else SEQUENTIAL,
                aspect="auto",
                interpolation="nearest",
            )
            ax.set(xticks=range(len(v.columns)), yticks=range(len(ids)), yticklabels=ids)
            ax.set_xticklabels([LABELS[n] for n in v.columns], rotation=38, ha="right")
            ax.tick_params(axis="y", labelsize=7.1)
            ax.spines[:].set_visible(False)
            panel(ax, j, METHODS[m])
        fig.colorbar(im, cax=fig.add_axes([0.26, 0.061, 0.49, 0.014]), orientation="horizontal")
        note(
            fig,
            "Read the left pair first, then the right pair. Each row follows one person across methods. "
            + (
                "Orange indicates a lower score than Baseline."
                if diff
                else "Darker cells indicate higher scores."
            ),
        )
        save(fig, root, 8, "_" + k + ("_difference" if diff else ""))


def validation(root, data, tests, header, k):
    scale = SCALE[k]
    fig, axes = canvas(
        (2, 3),
        (11.4, 7.9),
        "Comparing validation methods   /   " + UNIT[k],
        header,
        bottom=0.13,
        w=0.38,
        h=0.44,
    )
    x, y = [wide(data, m, "test_" + k) * scale for m in METHODS]
    for j, name in enumerate(NAMES):
        ax = axes.flat[j]
        panel(ax, j, LABELS[name])
        identity(ax, scale, "Within-session", "Cross-run")
        ax.scatter(x[name], y[name], s=18, color=COLORS[name], alpha=0.72, lw=0.35, edgecolor="white")
    ax = axes.flat[-1]
    rows = tests[(tests.family == "method") & (tests.metric == k)].set_index("experiment")
    panel(ax, 5, "Cross-run − within-session")
    bound = max(abs(rows.ci_low).max(), abs(rows.ci_high).max()) * 1.15
    ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(4))
    ax.set(
        yticks=range(5),
        yticklabels=list(LABELS.values()),
        ylim=(4.5, -0.5),
        xlim=(-bound, bound),
        xlabel=DELTA[k],
    )
    ax.axvline(0, ls="--", color=MUTED, lw=1)
    ax.grid(axis="x")
    for j, name in enumerate(NAMES):
        r = rows.loc[name]
        ax.plot([r.ci_low, r.ci_high], [j, j], color=COLORS[name], lw=2.2)
        ax.plot(r["mean"], j, "o", color=COLORS[name], mec="white", mew=0.6)
    note(
        fig,
        "Each point in A–E is one participant. Points above the diagonal have higher cross-run scores. F shows mean differences with 95% bootstrap CI.",
    )
    save(fig, root, 9, "_" + k)


def ranked(root, data, header, k):
    v = wide(data, CROSS, "test_" + k)
    d = ((v.motor_9 - v.baseline) * SCALE[k]).round(12).sort_values(ascending=False, kind="stable")
    limit = max(0.05 * SCALE[k], abs(d).max() * 1.34)
    fig, axes = canvas(
        (1, 2),
        (10, max(7, len(d) * 0.102 + 2)),
        "Cross-run change for each participant",
        header + "   /   Motor 9 minus Baseline",
        bottom=0.085,
        w=0.22,
    )
    for j, ids in enumerate(np.array_split(d.index.to_numpy(), 2)):
        ax = axes.flat[j]
        panel(ax, j, f"Ranks {d.index.get_loc(ids[0]) + 1}–{d.index.get_loc(ids[-1]) + 1}")
        ax.set(
            xlim=(-limit, limit),
            ylim=(len(ids) - 0.4, -0.7),
            yticks=range(len(ids)),
            yticklabels=ids,
            xlabel=DELTA[k],
        )
        ax.tick_params(axis="y", labelsize=7.3)
        ax.grid(axis="x")
        ax.axvline(0, color=MUTED, lw=0.9)
        for i, subject in enumerate(ids):
            value = d[subject]
            c = BLUE if value > 0 else ORANGE if value < 0 else MUTED
            ax.plot([0, value], [i, i], color=c, alpha=0.52, lw=1.6)
            ax.plot(value, i, "o", color=c, ms=3.6)
            text = f"{value:+.1f}" if k == "accuracy" else f"{value:+.3f}"
            ax.annotate(
                text if value else "0",
                (value, i),
                xytext=(5 if value >= 0 else -5, 0),
                textcoords="offset points",
                ha="left" if value >= 0 else "right",
                va="center",
                size=7.1,
            )
    note(
        fig,
        "Blue shows an increase, orange a decrease and grey a tie. Differences are estimates from the same three held-out runs.",
    )
    save(fig, root, 10, "_" + k)


def overview(root, data, agg, tests, header):
    fig, axes = canvas(
        (2, 2), (10.4, 8.2), "Cross-run ROC-AUC with nine electrodes", header, h=0.5, w=0.31, bottom=0.13
    )
    scores = wide(data, CROSS, "test_roc_auc")
    rows = agg[(agg.method == CROSS) & (agg.measure == "test_roc_auc")].set_index("experiment")
    primary = tests[tests.family == "primary"].iloc[0]
    score_plot(axes[0, 0], scores, "roc_auc", rows)
    scatter(axes[0, 1], scores, "roc_auc")
    histogram(
        axes[1, 0],
        scores,
        "roc_auc",
        primary,
        max(0.45, abs(scores.motor_9 - scores.baseline).max() * 1.05),
    )
    ax = axes[1, 1]
    for j, n in enumerate(NAMES):
        gap = wide(data, CROSS, "roc_auc_gap")[n]
        ax.scatter(
            j + np.random.default_rng(j).uniform(-0.25, 0.25, len(gap)),
            gap,
            color=COLORS[n],
            alpha=0.56,
            s=10,
            lw=0,
        )
        ax.plot(j, gap.mean(), "D", ms=5, color=INK)
    ax.axhline(0, ls="--", color=MUTED, lw=1)
    ax.set(xticks=range(5), xticklabels=list(LABELS.values()), ylabel="Training − test ROC-AUC")
    ax.grid(axis="y")
    for i, title in enumerate(
        ["Test scores", "Paired scores", "Motor 9 minus Baseline", "Generalization gaps"]
    ):
        panel(axes.flat[i], i, title)
    note(
        fig,
        "Diamonds show means. Intervals show 95% bootstrap CIs. Blue circles in B indicate gains, orange triangles losses and grey diamonds ties.",
    )
    save(fig, root, 0)


def main(folder):
    theme()
    data = load(folder)
    agg = pd.read_csv(folder / "aggregate_results.csv").query("cohort == 'validation'")
    tests = pd.read_csv(folder / "statistical_tests.csv").query("cohort == 'validation'")
    header = f"Validation cohort   /   {data.subject.nunique()} participants   /   S001 set aside"
    root = folder / "figures"
    layout(root, json.loads((folder / "experiment_config.json").read_text()))
    performance(root, data, agg, tests, header)
    overview(root, data, agg, tests, header)
    matrices(root, folder, data, header)
    for metric in METRICS:
        overfitting(root, data, header, metric)
        heatmaps(root, data, header, metric)
        validation(root, data, tests, header, metric)
        ranked(root, data, header, metric)


if __name__ == "__main__":
    main(folder_arg())
