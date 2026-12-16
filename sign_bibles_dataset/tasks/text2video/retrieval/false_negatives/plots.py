"""
Figures for REPORT.md, drawn from the files that ``measure.py``, ``mined.py`` and the hand labels leave behind.

Run ``measure.py`` (with every model to compare) and ``mined.py`` first, into the same ``--out``. Writes PNGs
to ``--figures-dir`` (by default the ``figures`` folder next to this file, which REPORT.md embeds).
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from importlib.resources import files
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from sign_bibles_dataset.tasks.text2video.retrieval.false_negatives.compare_models import (
    HAND_LABELS,
    RANDOM_PAIRS,
)
from sign_bibles_dataset.tasks.text2video.retrieval.false_negatives.embeddings import (
    DEFAULT_MODEL,
    load_embeddings,
    model_tag,
)
from sign_bibles_dataset.tasks.text2video.retrieval.false_negatives.measure import split_group
from sign_bibles_dataset.tasks.text2video.retrieval.false_negatives.parallels import load_relations
from sign_bibles_dataset.tasks.text2video.retrieval.splits import load_vref_books

FIGURES_DIR = Path(str(files(__package__) / "figures"))
DEFAULT_MODELS = ("sentence-transformers/all-MiniLM-L6-v2", DEFAULT_MODEL, "Qwen/Qwen3-Embedding-0.6B-Q")
NEAR_DUPLICATE = 0.85

# Categorical hues in fixed order, then text and axis inks (light mode).
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK_SECONDARY, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
# Hand-label relevance levels are ordered (3 -> 0): one hue, dark to light.
LABEL_RAMP = ("#0e3d7e", "#1b64be", "#338ced", "#84b9f3")

GROUPS = ("test", "test_unseen_language", "train+validation")
GROUP_COLORS = dict(zip(GROUPS, (BLUE, ORANGE, AQUA), strict=True))
SAME_CONTENT_SIGNALS = {
    "aland": "Same event (Aland parallel)",
    "sim>=0.85": "Similarity 0.85 or more",
    "sim>=0.80": "Similarity 0.80 or more",
}
THEMATIC_SIGNALS = {
    "xref>=20": "Cross-reference, 20+ votes",
    "xref>=5": "Cross-reference, 5+ votes",
    "xref>=1": "Cross-reference, any vote",
}
# hand_labels.csv `relevance`, worded as in LABELLING.md.
LEVELS = {
    3: "Says all the query says",
    2: "Most of it, or another occasion",
    1: "Related, but doesn't say it",
    0: "Unrelated",
}


def _style() -> None:
    mpl.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "font.size": 9,
            "axes.titlesize": 9.5,
            "axes.titleweight": "bold",
            "axes.titlecolor": INK,
            "axes.labelcolor": INK_SECONDARY,
            "axes.edgecolor": AXIS,
            "axes.linewidth": 0.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.6,
            "axes.axisbelow": True,
            "xtick.color": INK_SECONDARY,
            "ytick.color": INK_SECONDARY,
            "xtick.labelcolor": INK_SECONDARY,
            "ytick.labelcolor": INK,
            "legend.frameon": False,
            "legend.labelcolor": INK,
            "savefig.dpi": 200,
            "savefig.bbox": "tight",
        }
    )


def _title(fig: Figure, title: str, note: str) -> None:
    fig.suptitle(title, x=0.01, ha="left", fontsize=11, fontweight="bold", color=INK)
    fig.text(0.01, 0.005, note, ha="left", va="bottom", fontsize=7.5, color=INK_SECONDARY, wrap=True)


def flag_rates(summary: pd.DataFrame) -> Figure:
    """Share of video queries with a flagged negative, per signal and split group (``summary_<model>.csv``)."""
    video = summary[summary["task"] == "video"].set_index("group")
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), gridspec_kw={"wspace": 0.75})
    panels = (("Same content", SAME_CONTENT_SIGNALS, 1.0), ("Thematic link", THEMATIC_SIGNALS, 45.0))
    height = 0.26
    for ax, (name, signals, limit) in zip(axes, panels, strict=True):
        rows = np.arange(len(signals))
        for offset, group in enumerate(GROUPS):
            values = [video.loc[group, column] for column in signals]
            y = rows + (offset - 1) * height
            bars = ax.barh(y, values, height=height * 0.85, color=GROUP_COLORS[group],
                           label=f"{group} ({video.loc[group, 'queries']:,} queries)")  # fmt: skip
            ax.bar_label(bars, labels=[f"{v:.1f}%" for v in values], padding=2, fontsize=7.5, color=INK)
        ax.set_yticks(rows, list(signals.values()))
        ax.invert_yaxis()
        ax.set_xlim(0, limit)
        ax.xaxis.set_major_formatter(lambda x, _: f"{x:g}%")
        ax.grid(axis="y", visible=False)
        ax.set_title(f"{name} (x axis 0 to {limit:g}%)", loc="left")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.01, 0.93), ncol=3, fontsize=8)
    _title(fig, "Video queries with at least one flagged negative among their 9, by split",
           "Text similarity: bge-base-en-v1.5 on BSB verse text, the closest verse of the negative to the query verse. "
           "The panels have different x scales.")  # fmt: skip
    fig.subplots_adjust(top=0.74, bottom=0.17)
    return fig


def _random_pair_similarities(embeddings: dict[int, np.ndarray], seed: int = 0) -> np.ndarray:
    vrefs = np.array(sorted(embeddings))
    rng = np.random.default_rng(seed)
    a, b = rng.choice(vrefs, RANDOM_PAIRS), rng.choice(vrefs, RANDOM_PAIRS)
    return np.array([embeddings[x] @ embeddings[y] for x, y in zip(a, b, strict=True) if x != y])


def _pair_similarities(embeddings: dict[int, np.ndarray], pairs) -> np.ndarray:
    return np.array([embeddings[a] @ embeddings[b] for a, b in map(tuple, pairs)
                     if a in embeddings and b in embeddings])  # fmt: skip


def similarity_distributions(out: Path, data_dir: Path, models: Sequence[str]) -> Figure:
    """Similarity of random verse pairs against known parallels, one panel per embedding model."""
    relations = load_relations(data_dir, load_vref_books())
    xref20 = [p for p, v in relations.cross_references.items() if v >= 20]
    bins = np.arange(-0.2, 1.0001, 0.02)
    fig, axes = plt.subplots(1, len(models), figsize=(3.1 * len(models), 3.3), sharey=True)
    for ax, model in zip(np.atleast_1d(axes), models, strict=True):
        embeddings = load_embeddings(model, out)
        random_pairs = _random_pair_similarities(embeddings)
        groups = {
            f"Random verse pairs ({len(random_pairs):,})": (random_pairs, BLUE),
            f"Aland parallels ({len(_pair_similarities(embeddings, relations.aland_pairs)):,})": (
                _pair_similarities(embeddings, relations.aland_pairs), ORANGE),
            f"Cross-references, 20+ votes ({len(_pair_similarities(embeddings, xref20)):,})": (
                _pair_similarities(embeddings, xref20), AQUA),
        }  # fmt: skip
        for label, (values, color) in groups.items():
            density, edges = np.histogram(values, bins=bins, density=True)
            ax.stairs(density, edges, color=color, linewidth=1.8, label=label)
        cutoff = float(np.percentile(random_pairs, 99.9))
        ax.axvline(cutoff, color=INK_SECONDARY, linewidth=0.9, linestyle=(0, (3, 2)))
        ax.text(cutoff, ax.get_ylim()[1] * 0.97, f" 99.9th pct\n of random\n {cutoff:.2f}", fontsize=7,
                color=INK_SECONDARY, va="top")  # fmt: skip
        ax.set_title(model_tag(model), loc="left")
        ax.set_xlim(-0.1, 1.0)
        ax.set_xlabel("Cosine similarity of the two verses")
        ax.grid(axis="x", visible=False)
    np.atleast_1d(axes)[0].set_ylabel("Density")
    handles, labels = np.atleast_1d(axes)[0].get_legend_handles_labels()
    fig.legend(handles, [label.split(" (")[0] for label in labels], loc="upper left",
               bbox_to_anchor=(0.01, 0.93), ncol=3, fontsize=8)  # fmt: skip
    _title(fig, "Similarity of known parallels against random verse pairs, by embedding model",
           "BSB verse text. Random pairs: 50,000 pairs of verses that occur in the tasks. Parallels: verse pairs "
           "in one Aland pericope (Gospels), or OpenBible cross-references with 20+ votes.")  # fmt: skip
    fig.subplots_adjust(top=0.74, bottom=0.25, wspace=0.12)
    return fig


def hand_label_bands(labels: pd.DataFrame) -> Figure:
    """Hand labels of (query, closest negative verse) pairs, per bge similarity band (``hand_labels.csv``)."""
    levels = labels["relevance"].astype(int)
    counts = pd.crosstab(labels["bge_band"], levels).reindex(columns=list(LEVELS), fill_value=0)
    counts = counts.sort_index(ascending=False)
    names = [f"{band:.2f} and up" if band == counts.index.max() else f"{band:.2f} to {band + 0.05:.2f}"
             for band in counts.index]  # fmt: skip
    fig, ax = plt.subplots(figsize=(7.2, 2.9))
    left = np.zeros(len(counts))
    for (level, name), color in zip(LEVELS.items(), LABEL_RAMP, strict=True):
        values = counts[level].to_numpy()
        bars = ax.barh(names, values, left=left, height=0.6, color=color, label=f"{level}: {name}",
                       edgecolor="white", linewidth=1.5)  # fmt: skip
        ax.bar_label(bars, labels=[str(v) if v else "" for v in values], label_type="center", fontsize=8,
                     color="white" if level >= 2 else INK)  # fmt: skip
        left += values
    ax.invert_yaxis()
    ax.set_xlim(0, counts.sum(axis=1).max())
    ax.set_xlabel("Pairs labelled (12 per band)")
    ax.set_ylabel("bge-base-en-v1.5 similarity")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="upper left", bbox_to_anchor=(-0.02, 1.16), ncol=4, fontsize=7.5, handlelength=1.2,
              columnspacing=1.0)  # fmt: skip
    reviewed = int((labels["relevance_status"] == "reviewed").sum())
    if reviewed == len(labels):
        review = "all levels reviewed by a person"
    elif reviewed == 0:
        review = "levels proposed by Claude from a person's A-D labels, not yet reviewed"
    else:
        review = f"{reviewed} levels reviewed by a person, the rest proposed by Claude from a person's A-D labels"
    _title(fig, "Relevance of a query verse's closest negative verse (0-3, LABELLING.md)",
           f"{len(labels)} pairs, 12 per band, sampled by bge score. First labelled by Claude (an AI assistant); "
           f"{review}.")  # fmt: skip
    fig.subplots_adjust(top=0.8, bottom=0.27)
    return fig


def mined_vs_random(out: Path, model: str = DEFAULT_MODEL) -> Figure:
    """Closest-verse similarity of random negatives against the 9 most similar pool videos (``mined.py``)."""
    tag = model_tag(model)
    random_df = pd.read_parquet(out / f"negatives_{tag}.parquet", columns=["task", "split", "max_sim"])
    random_df = random_df[random_df["task"] == "video"]
    mined_df = pd.read_parquet(out / f"mined_video_{tag}.parquet", columns=["split", "max_sim"])
    bins = np.arange(0.0, 1.0001, 0.02)
    fig, axes = plt.subplots(1, len(GROUPS), figsize=(9, 3.4), sharey=True)
    for ax, group in zip(axes, GROUPS, strict=True):
        notes = []
        for name, frame, color in (("Random", random_df, BLUE), ("Mined", mined_df, ORANGE)):
            values = frame.loc[split_group(frame["split"]) == group, "max_sim"].to_numpy()
            density, edges = np.histogram(values, bins=bins, density=True)
            ax.stairs(density, edges, color=color, linewidth=1.8, label=f"{name} negatives")
            share = 100 * (values >= NEAR_DUPLICATE).mean()
            notes.append(f"{name}: mean {values.mean():.2f}, {share:.2f}% at {NEAR_DUPLICATE}+")
        ax.axvline(NEAR_DUPLICATE, color=INK_SECONDARY, linewidth=0.9, ymax=0.72, linestyle=(0, (3, 2)))
        ax.text(0.02, 0.97, "\n".join(notes), transform=ax.transAxes, va="top", fontsize=7, color=INK,
                linespacing=1.3)  # fmt: skip
        ax.set_title(group, loc="left")
        ax.set_xlim(0.3, 1.0)
        ax.set_xticks([0.4, 0.6, 0.8, 1.0])
        ax.grid(axis="x", visible=False)
    axes[0].set_ylim(0, axes[0].get_ylim()[1] * 1.45)  # headroom for the notes
    axes[0].set_ylabel("Density (per negative)")
    fig.supxlabel("Similarity of the negative's closest verse to the query verse", fontsize=9,
                  color=INK_SECONDARY, y=0.1)  # fmt: skip
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.01, 0.93), ncol=2, fontsize=8)
    _title(fig, "Random against mined negatives: how close the negative's closest verse is to the query",
           "Video task, bge-base-en-v1.5. Mined: the 9 pool videos of the same language and split most similar to "
           f"the query verse. Dashed line: {NEAR_DUPLICATE}; shares are of negatives, not queries.")  # fmt: skip
    fig.subplots_adjust(top=0.75, bottom=0.24, wspace=0.08)
    return fig


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0].strip())
    parser.add_argument("--out", type=Path, required=True, help="the --out of measure.py and mined.py")
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--models", nargs="+", default=list(DEFAULT_MODELS))
    parser.add_argument("--figures-dir", type=Path, default=FIGURES_DIR)
    args = parser.parse_args(argv)

    mpl.use("Agg")  # files only, no window
    _style()
    args.figures_dir.mkdir(parents=True, exist_ok=True)
    figures = {
        "flag_rates": lambda: flag_rates(pd.read_csv(args.out / f"summary_{model_tag(DEFAULT_MODEL)}.csv")),
        "similarity_by_model": lambda: similarity_distributions(args.out, args.data_dir, args.models),
        "hand_labels": lambda: hand_label_bands(pd.read_csv(HAND_LABELS)),
        "mined_vs_random": lambda: mined_vs_random(args.out),
    }
    for name, draw in figures.items():
        fig = draw()
        path = args.figures_dir / f"{name}.png"
        fig.savefig(path)
        plt.close(fig)
        print(path)


if __name__ == "__main__":
    main()
