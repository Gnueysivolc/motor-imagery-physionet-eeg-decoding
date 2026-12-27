"""Regenerate the electrode-study figures using the previous study's plotting theme."""

import json
from itertools import product
from design import ANATOMY, COUNT, ELECTRODES, OUT, SEED
from study import METHODS, METRICS, WITHIN, CROSS
from visualization import (
    theme,
    canvas,
    panel,
    note,
    identity,
    SCALE,
    UNIT,
    INK,
    MUTED,
    BLUE,
    ORANGE,
    plt,
    mne,
    pd,
    np,
)
from matplotlib.lines import Line2D

COLORS = {
    "motor_3": "#7855A6",
    "motor_9": BLUE,
    "motor_15": "#009E73",
    "motor_21": "#B65891",
    "posterior_9": "#CC79A7",
    "full_64": "#64748B",
    "random_9": "#C17D00",
}
LABEL = {key: key.replace("_", " ").title() for key in COLORS}
XS = np.array([3, 9, 15, 21, 64])
PANELS = list(product(METHODS, METRICS))
FIG = OUT / "figures"


def save(fig, name):
    FIG.mkdir(exist_ok=True)
    fig.canvas.draw()
    bounds = fig.get_tightbbox(fig.canvas.get_renderer())
    w, h = fig.get_size_inches()
    if min(bounds.x0, bounds.y0, w - bounds.x1, h - bounds.y1) < 0:
        print("Review bounds", name, bounds.bounds)
    for ext in ["svg", "pdf", "preview.png", "png"]:
        fig.savefig(FIG / f"{name}.{ext}", dpi=600 if ext == "png" else 150, facecolor="white")
    plt.close(fig)
    print("Saved", name, flush=True)


def tables():
    people = pd.read_csv(OUT / "participant_means.csv").query("cohort=='validation'")
    summary = pd.read_csv(OUT / "population_results.csv").set_index(
        ["components", "method", "measure", "montage"]
    )
    stats = pd.read_csv(OUT / "statistical_tests.csv")
    return people, summary, stats


def matrix(people, components, method, measure):
    selected = people[(people.components == components) & (people.method == method)]
    return selected.pivot(index="subject", columns="montage", values=measure)


def header(n, components):
    return f"Validation cohort   /   {n} participants   /   {components} CSP components   /   S001 set aside"


def title(m, k):
    return METHODS[m] + "   /   " + ("accuracy" if k == "accuracy" else "ROC-AUC")


def scalp():
    cfg = json.loads((OUT / "experiment_config.json").read_text())
    info = mne.create_info(ELECTRODES, cfg["sfreq"], "eeg")
    info.set_montage(mne.channels.make_standard_montage("fsaverage_1005"))
    fig, axes = canvas(
        (2, 4),
        (12, 7.3),
        "Electrode sets for imagined hand movements",
        "MNE fsaverage_1005 template   /   Superior view, nose toward the top   /   Identical projection in all panels",
        left=0.04,
        w=0.12,
        h=0.32,
        bottom=0.09,
    )
    for j, key in enumerate(COUNT[:4] + ["posterior_9", "random_9", "full_64"]):
        ax = axes.flat[j]
        code = "csp2_" + key if j < 4 else "csp4_" + ("random_001" if j == 5 else key)
        channels = cfg["experiments"][code]["channels"]
        mne.viz.plot_sensors(
            info,
            kind="topomap",
            axes=ax,
            show=False,
            sphere=(0.0, 0.0, 0.0, 0.108),
            pointsize=19,
            linewidth=0.4,
        )
        dots = ax.collections[0]
        dots.set_facecolor("#D4DDE6")
        dots.set_edgecolor("white")
        coords = dots.get_offsets()[[ELECTRODES.index(name) for name in channels]]
        ax.scatter(*coords.T, s=32, color=COLORS[key], lw=0.45, edgecolor="white", zorder=5)
        panel(ax, j, LABEL[key] + ("   ·   set 001" if j == 5 else ""))
    ax = axes[1, 3]
    ax.axis("off")
    ax.text(0.04, 0.89, "Reading the layouts", weight="bold", size=11)
    ax.text(
        0.04,
        0.76,
        "Color marks selected sensors.\nGrey marks unused sensors.\n\nA–D and G compare counts\nwith two CSP components.\n\nB and E–G compare locations\nwith four CSP components.",
        va="top",
        size=9.3,
        linespacing=1.55,
    )
    note(
        fig,
        "Set 001 is the first of 100 random draws. The analysis uses all 100 draws. Positions are template locations, not measured individual coordinates.",
    )
    save(fig, "01_montages")


def line(ax, summary, m, k, measure, color, marker, label):
    rows = summary.loc[(2, m, measure), :].loc[COUNT]
    mean = rows["mean"].values
    errors = np.array([mean - rows.ci_low, rows.ci_high - mean])
    ax.errorbar(
        XS,
        mean * SCALE[k],
        yerr=errors * SCALE[k],
        fmt=marker + "-",
        lw=1.6,
        color=color,
        ms=5.4,
        mec="white",
        mew=0.7,
        capsize=3,
        elinewidth=1.6,
        label=label,
        zorder=4,
    )


def count_axis(ax, k):
    ax.set(
        xticks=XS,
        xlim=(0.4, 67),
        xlabel="Number of electrodes",
        ylabel=UNIT[k],
        ylim=(-0.02 * SCALE[k], 1.04 * SCALE[k]),
    )
    ax.grid(axis="y")


def performance(people, summary, n):
    fig, axes = canvas(
        (2, 2), (10, 7.8), "Test performance across electrode counts", header(n, 2), bottom=0.165, h=0.49
    )
    for i, (m, k) in enumerate(PANELS):
        ax = axes.flat[i]
        panel(ax, i, title(m, k))
        count_axis(ax, k)
        ax.axhline(0.5 * SCALE[k], ls="--", lw=1, color=MUTED)
        scores = matrix(people, 2, m, "test_" + k)
        for x, key in zip(XS, COUNT):
            ax.scatter(np.full(n, x), scores[key] * SCALE[k], s=10, lw=0, alpha=0.28, color=COLORS[key])
        line(ax, summary, m, k, "test_" + k, INK, "o", "Test")
    fig.text(
        0.048,
        0.067,
        "3  Motor 3       9  Motor 9       15  Motor 15       21  Motor 21       64  Full 64",
        weight="bold",
        size=8.8,
    )
    note(
        fig,
        "Small dots show individuals. Lines connect means with 95% bootstrap intervals. Dashes mark chance. Both count and location change.",
    )
    save(fig, "02_count_performance")


def paired_plot(people, tests, n):
    fig, axes = canvas(
        (2, 2),
        (9.3, 10.4),
        "Motor 9 versus each participant’s Random 9 mean",
        header(n, 4),
        bottom=0.145,
        h=0.65,
        w=0.27,
    )
    for j, (m, k) in enumerate(PANELS):
        ax = axes.flat[j]
        panel(ax, j, title(m, k) + ("  *" if j == 3 else ""))
        scale = SCALE[k]
        identity(ax, scale, "Random 9 mean  ·  " + UNIT[k], "Motor 9  ·  " + UNIT[k])
        scores = matrix(people, 4, m, "test_" + k)
        d = (scores.motor_9 - scores.random_9).round(12)
        for mask, col, shape in [(d > 0, BLUE, "o"), (d < 0, ORANGE, "^"), (d == 0, INK, "D")]:
            ax.scatter(
                scores.random_9[mask] * scale,
                scores.motor_9[mask] * scale,
                color=col,
                alpha=0.8,
                s=23,
                marker=shape,
                edgecolor="white",
                lw=0.45,
            )
        row = tests[
            (tests.method == m) & (tests.measure == "test_" + k) & (tests.second == "random_9")
        ].iloc[0]
        a = 2 if k == "accuracy" else 4
        text = f"{sum(d > 0)} higher ({sum(d > 0) / n:.1%})   ·   {sum(d < 0)} lower   ·   {sum(d == 0)} tied"
        ax.text(0.5, -0.23, text, transform=ax.transAxes, ha="center", fontsize=8.2, weight="bold")
        label = f"Δ {row['mean']:+.{a}f}  [{row.ci_low:+.{a}f}, {row.ci_high:+.{a}f}]" + (
            " pp" if k == "accuracy" else ""
        )
        ax.text(0.5, -0.305, label, transform=ax.transAxes, ha="center", fontsize=8.3)
    note(
        fig,
        "* Primary exploratory contrast. Each point is one person. Δ = Motor 9 − Random 9, with 95% participant bootstrap CI. pp = percentage points.",
    )
    save(fig, "03_motor_vs_random")


def populations(people, n):
    pop = pd.read_csv(OUT / "random_population_means.csv").query("metric=='roc_auc'")
    ranks = pd.read_csv(OUT / "population_ranks.csv").query("metric=='roc_auc'").set_index("method")
    fig, axes = canvas(
        (1, 2),
        (10.8, 5.9),
        "Population ROC-AUC of the 100 random montages",
        header(n, 4),
        left=0.07,
        bottom=0.37,
        w=0.2,
    )
    means = people[people.components == 4].groupby(["method", "montage"]).test_roc_auc.mean()
    low = min(pop["mean"].min(), means.min()) - 0.006
    high = max(pop["mean"].max(), means.max()) + 0.006
    bins = np.linspace(low, high, 24)
    ymax = max(np.histogram(pop.loc[pop.method == m, "mean"], bins)[0].max() for m in METHODS)
    for i, m in enumerate(METHODS):
        ax = axes.flat[i]
        panel(ax, i, METHODS[m])
        values = pop.loc[pop.method == m, "mean"]
        ax.hist(values, bins=bins, color="#EDC476", edgecolor="white", lw=0.8)
        ax.set(
            xlim=(low, high),
            ylim=(0, ymax * 1.13),
            xlabel="Population mean ROC-AUC",
            ylabel="Random montages",
        )
        ax.grid(axis="y")
        for j, (key, style) in enumerate([("motor_9", "-"), ("posterior_9", "--"), ("full_64", ":")]):
            mean = means.loc[m, key]
            ax.axvline(mean, ls=style, color=COLORS[key], lw=2)
            x = j * 0.35
            ax.plot(
                [x, x + 0.057],
                [-0.34] * 2,
                color=COLORS[key],
                ls=style,
                lw=2,
                clip_on=False,
                transform=ax.transAxes,
            )
            ax.text(
                x + 0.069,
                -0.34,
                f"{LABEL[key]}\n{mean:.4f}",
                transform=ax.transAxes,
                va="center",
                size=8,
            )
        ax.text(
            0,
            -0.575,
            f"Motor 9 percentile rank   {ranks.loc[m, 'percentile']:.1f} / 100",
            transform=ax.transAxes,
            weight="bold",
            size=9.3,
        )
    note(
        fig,
        "Each histogram observation is the mean of one shared montage over the validation cohort. The horizontal scale is enlarged to compare means.",
    )
    save(fig, "04_random_population")


def violin(people, summary, n):
    fig, axes = canvas(
        (2, 2), (10, 7.6), "Anatomical comparison of test scores", header(n, 4), bottom=0.12, h=0.37
    )
    for i, (m, k) in enumerate(PANELS):
        ax = axes.flat[i]
        panel(ax, i, title(m, k))
        test = matrix(people, 4, m, "test_" + k) * SCALE[k]
        ax.grid(axis="y")
        ax.axhline(0.5 * SCALE[k], ls="--", lw=1, color=MUTED)
        for j, name in enumerate(ANATOMY):
            y = test[name].values
            color = COLORS[name]
            v = ax.violinplot(y, positions=[j], widths=0.85, showextrema=False)
            v["bodies"][0].set(facecolor=color, edgecolor=color, alpha=0.21)
            x = j + np.random.default_rng(SEED + j).uniform(-0.28, 0.28, len(y))
            ax.scatter(x, y, color=color, alpha=0.55, lw=0, s=9)
            ax.boxplot(
                y,
                positions=[j - 0.075],
                widths=0.11,
                showfliers=False,
                patch_artist=True,
                boxprops={"facecolor": "white", "edgecolor": INK},
                medianprops={"color": INK},
                whiskerprops={"color": INK},
                capprops={"color": INK},
                zorder=3,
            )
            r = summary.loc[(4, m, "test_" + k, name)]
            ax.vlines(j + 0.105, SCALE[k] * r.ci_low, SCALE[k] * r.ci_high, color=INK, lw=2, zorder=4)
            ax.plot(j + 0.105, y.mean(), "D", ms=5, color=INK, mew=0.6, mec="white", zorder=5)
        ax.set(
            xticks=range(4),
            xticklabels=["Motor 9", "Posterior 9", "Random 9 mean", "Full 64"],
            ylabel=UNIT[k],
            ylim=(-0.02 * SCALE[k], 1.04 * SCALE[k]),
        )
    note(
        fig,
        "One dot per person. Boxes show medians and quartiles. Diamonds show means with 95% bootstrap intervals. Dashes mark chance.",
    )
    save(fig, "05_anatomy")


def gaps(summary, n, k):
    fig, axes = canvas(
        (2, 2),
        (10.4, 7.8),
        "Training, testing and generalization gaps   /   " + UNIT[k],
        header(n, 2),
        bottom=0.16,
        h=0.52,
        w=0.26,
    )
    for i, m in enumerate(METHODS):
        ax, b = axes[i]
        count_axis(ax, k)
        count_axis(b, k)
        panel(ax, 2 * i, METHODS[m] + "   /   scores")
        panel(b, 2 * i + 1, METHODS[m] + "   /   training − test")
        line(ax, summary, m, k, "train_" + k, MUTED, "s", "Training")
        line(ax, summary, m, k, "test_" + k, BLUE, "o", "Testing")
        ax.axhline(0.5 * SCALE[k], ls="--", lw=1, color=MUTED)
        line(b, summary, m, k, k + "_gap", ORANGE, "D", "Gap")
        b.set(
            ylim=(-0.02 * SCALE[k], 0.6 * SCALE[k]),
            ylabel="Gap (percentage points)" if k == "accuracy" else "ROC-AUC gap",
        )
        b.axhline(0, color=MUTED, lw=0.8)
    fig.legend(
        [axes[0, 0].lines[0], axes[0, 0].lines[3], axes[0, 1].lines[0]],
        ["Training", "Testing", "Gap"],
        ncol=3,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.043),
    )
    note(
        fig,
        "Means with 95% bootstrap intervals. Counts 3–21 are nested sensorimotor sets. The 64-electrode set covers the full head. Dashes mark chance.",
    )
    save(fig, "06_gap_" + k)


def ranking(n):
    d = pd.read_csv(OUT / "random_comparison.csv")
    d = d[(d.cohort == "validation") & (d.method == CROSS) & (d.metric == "roc_auc")].sort_values(
        "percentile", ascending=False, kind="stable"
    )
    p = d.percentile
    fig, axes = canvas(
        (1, 3),
        (12.3, 11.5),
        "Individual rank of Motor 9 among 100 random montages",
        header(n, 4) + "   /   Cross-run ROC-AUC",
        bottom=0.1,
        left=0.06,
        w=0.35,
    )
    ax = axes[0, 0]
    ax.set_position([0.065, 0.53, 0.24, 0.36])
    panel(ax, 0, "Rank distribution")
    ax.hist(p, bins=np.arange(0, 101, 10), color=BLUE, alpha=0.82, edgecolor="white")
    ax.set(xlim=(0, 100), xticks=[0, 25, 50, 75, 100], xlabel="Percentile rank", ylabel="Participants")
    ax.axvline(50, ls="--", color=INK)
    ax.grid(axis="y")
    for i, cut in enumerate([75, 90]):
        fig.text(0.065, 0.43 - i * 0.103, f"Above the {cut}th percentile", weight="bold", size=10)
        fig.text(
            0.065,
            0.396 - i * 0.103,
            f"{(p > cut).sum()} / {n}   ({(p > cut).mean():.1%})",
            size=15,
            color=BLUE,
        )
    fig.text(
        0.065,
        0.22,
        "Each rank compares one person’s\nMotor 9 score with their own 100\nrandom scores. Ties receive half credit.\n\nThe dashed line is the 50th percentile.",
        size=9,
        linespacing=1.5,
        va="top",
    )
    for j, indices in enumerate(np.array_split(np.arange(n), 2)):
        ax = axes[0, j + 1]
        panel(ax, j + 1, f"Ranks {indices[0] + 1}–{indices[-1] + 1}")
        values = p.iloc[indices].to_numpy()
        rows = np.arange(len(values))
        ax.hlines(rows, 50, values, color="#C1D6E4", lw=1.5)
        ax.scatter(values, rows, c=[BLUE if x >= 50 else ORANGE for x in values], s=13, zorder=4)
        ax.axvline(50, ls="--", lw=1, color=MUTED)
        ax.set(
            xticks=[0, 25, 50, 75, 100],
            xlabel="Percentile rank",
            xlim=(-2, 102),
            yticks=rows,
            yticklabels=d.subject.iloc[indices],
            ylim=(len(values) - 0.4, -0.6),
        )
        ax.tick_params(axis="y", labelsize=7.3)
        ax.grid(axis="x")
    note(
        fig,
        "B and C list participants from highest to lowest percentile. A rank of 100 means Motor 9 exceeded every sampled montage for that person.",
    )
    save(fig, "07_individual_ranks")


def forest(tests, n):
    fig, axes = canvas(
        (2, 2),
        (12.7, 9.2),
        "Paired differences in test performance",
        f"Validation cohort   /   {n} participants   /   Mean change and 95% bootstrap interval   /   * Primary exploratory comparison",
        left=0.16,
        w=1.43,
        h=0.44,
        bottom=0.13,
    )
    fig.subplots_adjust(right=0.84)
    for i, (components, k) in enumerate(product([4, 2], ["roc_auc", "accuracy"])):
        ax = axes.flat[i]
        subset = tests[(tests.measure == "test_" + k) & (tests.components == components)]
        label = "ROC-AUC" if k == "roc_auc" else "accuracy (pp)"
        a = 3 if k == "roc_auc" else 2
        panel(ax, i, f"{components} CSP components   /   {label}")
        ticks = []
        for j, (_, r) in enumerate(subset[subset.method == CROSS].iterrows()):
            ticks.append(LABEL[r["first"]] + " − " + LABEL[r.second])
            for m, offset, c, marker in [(CROSS, -0.16, BLUE, "o"), (WITHIN, 0.16, MUTED, "s")]:
                row = subset[
                    (subset["first"] == r["first"]) & (subset.second == r.second) & (subset.method == m)
                ].iloc[0]
                y = j + offset
                ax.plot([row.ci_low, row.ci_high], [y, y], color=c, lw=1.9)
                ax.plot(row["mean"], y, marker, color=c, ms=5.4, mec="white", mew=0.6)
                ax.text(
                    1.02,
                    y,
                    f"{row['mean']:+.{a}f}  [{row.ci_low:+.{a}f}, {row.ci_high:+.{a}f}]"
                    + (" *" if row.primary else ""),
                    transform=ax.get_yaxis_transform(),
                    size=7.9,
                    va="center",
                    weight="bold" if row.primary else "normal",
                )
        bound = tests[tests.measure == "test_" + k][["ci_low", "ci_high"]].abs().max().max() * 1.12
        ax.set_xticks([-0.05, 0, 0.05] if k == "roc_auc" else [-5, -2.5, 0, 2.5, 5])
        ax.set(
            yticks=range(len(ticks)),
            yticklabels=ticks,
            ylim=(len(ticks) - 0.5, -0.5),
            xlim=(-bound, bound),
            xlabel="Mean difference",
        )
        ax.grid(axis="x")
        ax.axvline(0, ls="--", lw=0.9, color=MUTED)
    fig.legend(
        [Line2D([], [], color=BLUE, marker="o"), Line2D([], [], color=MUTED, marker="s")],
        ["Cross-run", "Within-session"],
        ncol=2,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.04),
    )
    note(
        fig,
        "Positive values favor the first montage. Random 9 is each person’s mean over 100 sets. Accuracy changes are in percentage points (pp).",
    )
    save(fig, "08_forest")


def main():
    theme()
    people, summary, tests = tables()
    summary = summary.sort_index()
    n = people.subject.nunique()
    scalp()
    performance(people, summary, n)
    paired_plot(people, tests, n)
    populations(people, n)
    violin(people, summary, n)
    for k in METRICS:
        gaps(summary, n, k)
    ranking(n)
    forest(tests, n)


if __name__ == "__main__":
    main()
