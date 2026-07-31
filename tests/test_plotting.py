import hashlib

import pandas as pd
import pytest

from retina_vessel_density.plotting import holm_adjust, make_legend_handles, plot_results


def example_frame():
    rows = []
    for zone in range(3):
        for group, values in {"Example A": [10, 12, 14], "Example B": [20, 22, 24]}.items():
            for index, value in enumerate(values):
                rows.append(
                    {
                        "image": f"sample_{group[-1]}_{index}",
                        "group": group,
                        "zone_index": zone,
                        "zone_label": f"{zone * 10}-{(zone + 1) * 10}%",
                        "vessel_density": value + zone,
                    }
                )
    return pd.DataFrame(rows)


def test_holm_adjustment_is_monotonic_in_sorted_order():
    assert holm_adjust([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])


def test_plot_requires_explicit_columns(tmp_path):
    with pytest.raises(ValueError, match="Missing result columns"):
        plot_results(pd.DataFrame({"group": ["A"]}), tmp_path / "plot.png")


def test_plot_is_deterministic_for_the_same_seed(tmp_path):
    first = tmp_path / "first.png"
    second = tmp_path / "second.png"

    plot_results(example_frame(), first, seed=42)
    plot_results(example_frame(), second, seed=42)

    assert hashlib.sha256(first.read_bytes()).digest() == hashlib.sha256(second.read_bytes()).digest()


def test_legend_handles_keep_distinct_group_colors():
    handles = make_legend_handles(["Example A", "Example B"], ["#202020", "#d95f5f"])

    assert [handle.get_label() for handle in handles] == ["Example A", "Example B"]
    assert handles[0].get_markerfacecolor() != handles[1].get_markerfacecolor()
