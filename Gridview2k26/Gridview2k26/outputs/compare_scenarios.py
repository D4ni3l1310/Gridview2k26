from __future__ import annotations

from pathlib import Path
import argparse
import re
import textwrap

import matplotlib.pyplot as plt
import pandas as pd

from visualization_scalable_word import (
    WORD_FIGSIZE_IN,
    PLOT_DPI,
    aggregate_community,
    build_daily_energy_table,
    load_results,
    summarize_scenario,
)

IGNORED_DIR_NAMES = {
    "vergleich_output",
    "plots",
    "plots_scalable",
    "__pycache__",
}

PREFERRED_ORDER = ["no_bat", "base_case", "2x_bat"]


plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
    "font.size": 11,
    "axes.titlesize": 11,
    "axes.labelsize": 11,
    "xtick.labelsize": 11,
    "ytick.labelsize": 11,
    "legend.fontsize": 11,
})


def _scenario_label_from_path(path: Path) -> str:
    return path.parent.name.strip() or "Szenario"


def _normalize_label(label: str) -> str:
    return re.sub(r"\s+", "_", label.strip().lower())


def _display_label(label: str) -> str:
    normalized = _normalize_label(label)
    pretty_map = {
        "no_bat": "ohne Batteriespeicher",
        "base_case": "Standardspeicher",
        "2x_bat": "doppelte Speicherkapazität",
    }
    return pretty_map.get(normalized, label.replace("_", " "))


def _headroom(value: float, factor: float = 1.1) -> float:
    if value <= 0:
        return 1.0
    return value * factor


def _find_result_files(project_root: Path) -> list[Path]:
    outputs_root = project_root / "outputs"
    if not outputs_root.exists():
        return []

    scenario_files: dict[Path, Path] = {}
    for pattern in ("**/results_with_community_columns.csv", "**/results.csv"):
        for path in sorted(outputs_root.glob(pattern)):
            if not path.is_file():
                continue
            parent = path.parent.resolve()
            if parent.name in IGNORED_DIR_NAMES:
                continue
            if any(part in IGNORED_DIR_NAMES for part in path.parts):
                continue
            if parent == outputs_root.resolve():
                continue

            existing = scenario_files.get(parent)
            if existing is None or path.name == "results_with_community_columns.csv":
                scenario_files[parent] = path

    return sorted(scenario_files.values(), key=lambda p: _sort_key(_scenario_label_from_path(p)))


def _sort_key(label: str) -> tuple[int, str]:
    normalized = _normalize_label(label)
    if normalized in PREFERRED_ORDER:
        return (PREFERRED_ORDER.index(normalized), normalized)
    return (len(PREFERRED_ORDER), normalized)


def _scenario_metrics(result_file: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    df = aggregate_community(load_results(result_file))
    daily = build_daily_energy_table(df)
    summary = summarize_scenario(df)
    return df, daily, summary


def _pick_baseline_label(summary_table: pd.DataFrame) -> str:
    labels = summary_table["Szenario"].tolist()
    normalized = {_normalize_label(label): label for label in labels}

    for candidate in ("no_bat", "ohne_batteriespeicher", "ohne_speicher"):
        if candidate in normalized:
            return normalized[candidate]

    return summary_table.sort_values("Öffentlicher Netzbezug [kWh]", ascending=False).iloc[0]["Szenario"]


def _guess_project_root(start_dir: str | Path | None = None) -> Path:
    if start_dir is not None:
        return Path(start_dir).resolve()
    return Path(__file__).resolve().parents[1]


def _read_metric(metric_map: dict[str, float], *names: str) -> float:
    for name in names:
        if name in metric_map:
            return float(metric_map[name])
    raise KeyError(f"Keine der Kennzahlen gefunden: {', '.join(names)}")


def _place_legend_left(ax, *, anchor_x: float = -0.34, wrap_width: int = 26) -> None:
    handles, labels = ax.get_legend_handles_labels()
    if not handles:
        return
    wrapped = [textwrap.fill(label, width=wrap_width, break_long_words=False, break_on_hyphens=False) for label in labels]
    ax.legend(
        handles,
        wrapped,
        loc="center left",
        bbox_to_anchor=(anchor_x, 0.5),
        borderaxespad=0.0,
        frameon=False,
        handlelength=2.2,
        labelspacing=0.8,
    )


def create_scenario_comparison(search_root: str | Path | None = None, output_dir: str | Path | None = None) -> Path:
    project_root = _guess_project_root(search_root)

    if output_dir is None:
        output_path = project_root / "outputs" / "vergleich_output"
    else:
        output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    result_files = _find_result_files(project_root)
    if len(result_files) < 2:
        raise ValueError(
            "Es wurden weniger als zwei Szenario-Ergebnisdateien gefunden. "
            "Lege die Szenario-Resultate unter 'outputs/<szenario>/' ab und starte das Skript erneut."
        )

    summaries = []
    daily_grid = {}

    for result_file in result_files:
        label = _scenario_label_from_path(result_file)
        _, daily, summary = _scenario_metrics(result_file)

        metric_map = dict(zip(summary["Kennzahl"], summary["Wert"]))
        summaries.append({
            "Szenario": label,
            "Szenario Anzeige": _display_label(label),
            "Quelle": str(result_file.relative_to(project_root)),
            "Gesamtverbrauch [kWh]": _read_metric(metric_map, "Gesamtverbrauch [kWh]"),
            "Gesamterzeugung [kWh]": _read_metric(metric_map, "Gesamterzeugung [kWh]"),
            "Öffentlicher Netzbezug [kWh]": _read_metric(metric_map, "Öffentlicher Netzbezug [kWh]"),
            "Batterieladung [kWh]": _read_metric(metric_map, "Geladene Speicherenergie [kWh]", "Batterieladung [kWh]"),
            "Batterieabgabe [kWh]": _read_metric(metric_map, "Abgegebene Speicherenergie [kWh]", "Batterieabgabe [kWh]"),
            "Autarkiegrad [-]": _read_metric(metric_map, "Autarkiegrad [-]"),
        })
        daily_grid[label] = daily["daily_public_grid_import_kwh"].rename(label)

    summary_table = pd.DataFrame(summaries)
    summary_table["sort_key"] = summary_table["Szenario"].map(lambda s: _sort_key(s))
    summary_table = summary_table.sort_values("sort_key").drop(columns="sort_key").reset_index(drop=True)
    baseline_label = _pick_baseline_label(summary_table)

    baseline_total = float(
        summary_table.loc[summary_table["Szenario"] == baseline_label, "Öffentlicher Netzbezug [kWh]"].iloc[0]
    )
    summary_table["Differenz zu Basis [kWh]"] = (
        summary_table["Öffentlicher Netzbezug [kWh]"] - baseline_total
    )
    summary_table["Vermiedener Netzbezug ggü. Basis [kWh]"] = -summary_table["Differenz zu Basis [kWh]"]
    summary_table["Netzbezugsreduktion ggü. Basis [%]"] = summary_table[
        "Vermiedener Netzbezug ggü. Basis [kWh]"
    ].div(baseline_total).mul(100)
    summary_table.to_csv(output_path / "scenario_comparison_summary.csv", index=False)

    ordered_labels = summary_table["Szenario"].tolist()
    daily_compare = pd.concat([daily_grid[label] for label in ordered_labels], axis=1).sort_index()
    daily_compare.to_csv(output_path / "scenario_daily_grid_import.csv")

    baseline_daily = daily_compare[baseline_label]
    daily_difference = pd.DataFrame(index=daily_compare.index)
    for label in ordered_labels:
        if label == baseline_label:
            continue
        daily_difference[label] = baseline_daily - daily_compare[label]
    if not daily_difference.empty:
        daily_difference.to_csv(output_path / "scenario_daily_grid_difference_vs_baseline.csv")

    fig, ax = plt.subplots(figsize=WORD_FIGSIZE_IN)
    for label in ordered_labels:
        total_import = float(
            summary_table.loc[summary_table["Szenario"] == label, "Öffentlicher Netzbezug [kWh]"].iloc[0]
        )
        legend_label = f"{_display_label(label)} ({total_import:.1f} kWh ges.)"
        ax.plot(daily_compare.index, daily_compare[label], linewidth=2, label=legend_label)

    ax.set_title("Täglicher öffentlicher Netzbezug im Szenariovergleich")
    ax.set_xlabel("Zeit")
    ax.set_ylabel("Öffentlicher Netzbezug [kWh/Tag]")
    ax.set_ylim(0, _headroom(float(daily_compare.max().max())))
    ax.grid(True, alpha=0.35, linewidth=0.6)
    _place_legend_left(ax, anchor_x=-0.34, wrap_width=24)
    fig.subplots_adjust(left=0.36, right=0.98, top=0.90, bottom=0.15)
    fig.savefig(output_path / "scenario_daily_grid_import_comparison.png", dpi=PLOT_DPI)
    plt.close(fig)

    print(f"Szenariovergleich gespeichert in: {output_path}")
    print(f"Basisszenario für die Vergleichswerte: {baseline_label}")
    print("Einbezogene Ergebnisdateien:")
    for result_file in result_files:
        print(f"- {result_file.relative_to(project_root)}")
    return output_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Vergleicht automatisch alle vorhandenen Szenario-Ergebnisse im Projekt.")
    parser.add_argument(
        "search_root",
        nargs="?",
        default=None,
        help="Optionaler Projektordner. Standard ist automatisch der Projektordner dieses Skripts.",
    )
    parser.add_argument(
        "output_dir",
        nargs="?",
        default=None,
        help="Optionaler Ausgabeordner für Vergleichsgrafiken.",
    )
    args = parser.parse_args()

    create_scenario_comparison(args.search_root, args.output_dir)
