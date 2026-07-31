"""Deterministic statistics and visualization for tidy result tables."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu


REQUIRED_COLUMNS = {"image", "group", "zone_index", "zone_label", "vessel_density"}


def make_legend_handles(groups: list[str], colors: list[str]) -> list[Line2D]:
    return [
        Line2D(
            [],
            [],
            linestyle="none",
            marker="o",
            markersize=7,
            markerfacecolor=color,
            markeredgecolor=color,
            label=group,
        )
        for group, color in zip(groups, colors, strict=True)
    ]


def holm_adjust(p_values: list[float]) -> list[float]:
    count = len(p_values)
    order = sorted(range(count), key=lambda index: p_values[index])
    adjusted = [0.0] * count
    running_max = 0.0
    for rank, index in enumerate(order):
        running_max = max(running_max, p_values[index] * (count - rank))
        adjusted[index] = min(running_max, 1.0)
    return adjusted


def plot_results(frame: pd.DataFrame, output_path: Path | str, seed: int = 42) -> None:
    missing = sorted(REQUIRED_COLUMNS.difference(frame.columns))
    if missing:
        raise ValueError(f"Missing result columns: {', '.join(missing)}")
    groups = list(dict.fromkeys(frame["group"].astype(str)))
    if len(groups) != 2:
        raise ValueError("Plotting requires exactly two explicit groups")
    zones = sorted(int(value) for value in frame["zone_index"].unique())
    labels = [
        str(frame.loc[frame["zone_index"] == zone, "zone_label"].iloc[0]) for zone in zones
    ]
    values = {
        (group, zone): frame.loc[
            (frame["group"].astype(str) == group) & (frame["zone_index"] == zone),
            "vessel_density",
        ].dropna().to_numpy(dtype=float)
        for group in groups
        for zone in zones
    }
    raw_p = []
    for zone in zones:
        left, right = values[(groups[0], zone)], values[(groups[1], zone)]
        raw_p.append(
            float(mannwhitneyu(left, right, alternative="two-sided").pvalue)
            if len(left) >= 2 and len(right) >= 2
            else 1.0
        )
    adjusted = holm_adjust(raw_p)
    rng = np.random.default_rng(seed)
    colors = ["#202020", "#d95f5f"]
    fig, ax = plt.subplots(figsize=(13, 6.5))
    x = np.arange(len(zones), dtype=float)
    offsets = [-0.18, 0.18]
    for group_index, group in enumerate(groups):
        for zone_index, zone in enumerate(zones):
            y = values[(group, zone)]
            center = x[zone_index] + offsets[group_index]
            jitter = rng.uniform(-0.07, 0.07, len(y))
            ax.scatter(center + jitter, y, s=30, color=colors[group_index], alpha=0.8)
            if len(y):
                mean = float(np.mean(y))
                sd = float(np.std(y, ddof=1)) if len(y) > 1 else 0.0
                ax.errorbar(
                    center,
                    mean,
                    yerr=sd,
                    fmt="_",
                    markersize=18,
                    markeredgewidth=3,
                    capsize=4,
                    color=colors[group_index],
                )
    for index, p_value in enumerate(adjusted):
        if p_value < 0.05:
            label = "***" if p_value < 0.001 else "**" if p_value < 0.01 else "*"
            top = max(np.max(values[(group, zones[index])]) for group in groups)
            ax.text(x[index], top * 1.05 if top else 0.5, label, ha="center")
    ax.set_xticks(x, labels, rotation=30, ha="right")
    ax.set_xlabel("Distance from optic-nerve center (% of annotated radius)")
    ax.set_ylabel("Vessel-positive area per 100 units of tissue-positive area")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(handles=make_legend_handles(groups, colors), frameon=False)
    fig.tight_layout()
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180, metadata={"Software": "retina-vessel-density"})
    plt.close(fig)
