from __future__ import annotations

from pathlib import Path
import shutil

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Die Simulation arbeitet mit 10-Minuten-Schritten. Für Energiewerte wird Leistung [kW]
# daher mit 10/60 h multipliziert.
DT_HOURS = 10 / 60
FIXED_DETAIL_START_STR = "2026-03-20 00:00:00"
FIXED_DETAIL_END_STR = "2026-03-23 00:00:00"
PLOT_DPI = 600

# Word-Zielgröße aus der Bachelorarbeit: 16 cm x 11,43 cm.
WORD_FIGSIZE_IN = (16 / 2.54, 11.43 / 2.54)
DETAIL_FIGSIZE_IN = (16 / 2.54, 13.2 / 2.54)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
    "font.size": 8,
    "axes.titlesize": 9,
    "axes.labelsize": 8,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 8,
})

# Einheitliche, klar unterscheidbare Farbzuordnung für alle Auswertungen.
SERIES_STYLES: dict[str, dict[str, object]] = {
    "Täglicher Stromverbrauch der Gemeinschaft": {"color": "#1f77b4", "linestyle": "-"},
    "Tägliche Stromerzeugung der Gemeinschaft": {"color": "#ff7f0e", "linestyle": "-"},
    "Täglicher öffentlicher Netzbezug": {"color": "#2ca02c", "linestyle": "-"},
    "Elektrischer Stromverbrauch der Gemeinschaft": {"color": "#1f77b4", "linestyle": "-"},
    "Elektrische Stromerzeugung der Gemeinschaft": {"color": "#ff7f0e", "linestyle": "-"},
    "Öffentlicher Netzbezug": {"color": "#2ca02c", "linestyle": "-"},
    "Ladeleistung der Batteriespeicher": {"color": "#d62728", "linestyle": "-"},
    "Entladeleistung der Batteriespeicher": {"color": "#9467bd", "linestyle": "-"},
    "Gesamtspeicherinhalt": {"color": "#8c564b", "linestyle": "--"},
    "Mittlere tägliche Globalstrahlung": {"color": "#17becf", "linestyle": "-"},
    "Mittlere tägliche Windgeschwindigkeit": {"color": "#7f7f7f", "linestyle": "--"},
    "Globalstrahlung": {"color": "#17becf", "linestyle": "-"},
    "Windgeschwindigkeit": {"color": "#7f7f7f", "linestyle": "--"},
}


def _save_figure_sharp(fig, out_path: Path) -> None:
    """Speichert Diagramme in hoher PNG-Auflösung.

    Die Abbildungsgröße bleibt auf die Word-Zielgröße ausgelegt. Durch 600 dpi
    werden Linien, Achsen und Beschriftungen beim Einfügen in Word deutlich
    schärfer dargestellt als bei niedrigeren PNG-Auflösungen.
    """
    fig.savefig(
        out_path,
        dpi=PLOT_DPI,
        bbox_inches="tight",
        pad_inches=0.04,
        facecolor="white",
        edgecolor="none",
    )


def _save_vector_copies(fig, out_path: Path) -> None:
    """Speichert zusätzlich PDF- und SVG-Versionen für maximale Schärfe.

    PNG bleibt die Standardausgabe. PDF/SVG können optional verwendet werden,
    wenn die Abbildungen beim Einfügen oder beim PDF-Export der Arbeit noch
    schärfer erscheinen sollen.
    """
    for suffix in (".pdf", ".svg"):
        fig.savefig(
            out_path.with_suffix(suffix),
            bbox_inches="tight",
            pad_inches=0.04,
            facecolor="white",
            edgecolor="none",
        )


def _style_for(label: str) -> dict[str, object]:
    return dict(SERIES_STYLES.get(label, {}))


def _plot_series(ax, x, y, label: str, *, linewidth: float = 1.05):
    return ax.plot(x, y, label=label, linewidth=linewidth, **_style_for(label))[0]


def _num_series(df: pd.DataFrame, col: str) -> pd.Series:
    if col in df.columns:
        return pd.to_numeric(df[col], errors="coerce").fillna(0.0)
    return pd.Series(0.0, index=df.index, dtype=float)


def _add_headroom(max_value: float, factor: float = 1.10, fallback: float = 1.0) -> float:
    max_value = float(max_value) if pd.notna(max_value) else 0.0
    if max_value <= 0:
        return fallback
    return max_value * factor


def _style_axis(ax) -> None:
    ax.grid(True, alpha=0.35, linewidth=0.6)
    ax.margins(x=0)


def _to_timestamp(value) -> pd.Timestamp:
    return pd.Timestamp(value)


def _build_uniform_year_ticks(index: pd.Index, desired_ticks: int = 13) -> tuple[list[int], list[str]]:
    if len(index) == 0:
        return [0], [""]

    n = len(index)
    if n == 1:
        ts = pd.Timestamp(index[0])
        return [0], [ts.strftime("%d.%m.%y")]

    tick_count = min(desired_ticks, n)
    raw_positions = np.linspace(0, n - 1, num=tick_count)
    positions = [int(round(p)) for p in raw_positions]

    dedup_positions: list[int] = []
    for pos in positions:
        if pos not in dedup_positions:
            dedup_positions.append(pos)
    if dedup_positions[-1] != n - 1:
        dedup_positions.append(n - 1)

    labels = [pd.Timestamp(index[pos]).strftime("%d.%m.%y") for pos in dedup_positions]
    return dedup_positions, labels


def _apply_uniform_year_axis(ax, index: pd.Index) -> None:
    if len(index) == 0:
        return
    positions, labels = _build_uniform_year_ticks(index)
    ax.set_xlim(0, len(index) - 1)
    ax.set_xticks(positions)
    ax.set_xticklabels(labels, rotation=45, ha="right")


def _apply_detail_date_axis(ax, start, end) -> None:
    start_ts = _to_timestamp(start)
    end_ts = _to_timestamp(end)
    ax.set_xlim(start_ts, end_ts)
    ax.xaxis.set_major_locator(mdates.HourLocator(byhour=[0, 12]))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d.%m. %H:%M"))


def _deduplicate_legend_entries(handles, labels):
    unique = []
    seen = set()
    for handle, label in zip(handles, labels):
        if not label or label in seen:
            continue
        unique.append((handle, label))
        seen.add(label)
    return unique


def _save_combined_legend_image(handles, labels, out_path: Path, title: str = "Legende") -> None:
    entries = _deduplicate_legend_entries(handles, labels)
    if not entries:
        return

    unique_handles = [h for h, _ in entries]
    unique_labels = [l for _, l in entries]
    n = len(unique_labels)
    ncol = 1 if n <= 5 else 2
    nrows = (n + ncol - 1) // ncol

    fig_width = WORD_FIGSIZE_IN[0]
    fig_height = max(1.05, 0.38 * nrows + 0.50)
    fig, ax = plt.subplots(figsize=(fig_width, fig_height))
    ax.axis("off")
    legend = ax.legend(
        unique_handles,
        unique_labels,
        loc="center",
        frameon=True,
        fancybox=False,
        edgecolor="black",
        framealpha=1.0,
        ncol=ncol,
        title=title,
        columnspacing=1.2,
        handlelength=2.5,
        handletextpad=0.7,
        borderpad=0.7,
    )
    legend.get_frame().set_linewidth(0.6)
    legend.get_title().set_fontsize(10)
    legend.get_title().set_fontweight("normal")
    try:
        legend.get_title().set_underline(True)
    except AttributeError:
        pass

    fig.savefig(out_path, dpi=PLOT_DPI, bbox_inches="tight", pad_inches=0.04, transparent=True)
    plt.close(fig)


def _clean_output_dir(out_dir: Path) -> None:
    """Entfernt alte Diagramme und alte Auswertungsdateien aus dem Plot-Ordner."""
    if not out_dir.exists():
        out_dir.mkdir(parents=True, exist_ok=True)
        return

    removable_suffixes = {".png", ".jpg", ".jpeg", ".svg", ".pdf", ".txt", ".csv"}
    for path in out_dir.iterdir():
        if path.is_file() and path.suffix.lower() in removable_suffixes:
            path.unlink()
        elif path.is_dir() and path.name == "__pycache__":
            shutil.rmtree(path)


def _resolve_weather_csv_path(csv_path: str | Path, weather_csv_path: str | Path | None = None) -> Path | None:
    if weather_csv_path is not None:
        candidate = Path(weather_csv_path)
        return candidate if candidate.exists() else None

    csv_path = Path(csv_path)
    candidates = [
        csv_path.with_name("weather_data.csv"),
        csv_path.parent / "weather_data.csv",
        csv_path.parent.parent / "weather_data.csv",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


def load_results(csv_path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    return df.sort_values("timestamp").reset_index(drop=True)


def load_weather(weather_csv_path: str | Path) -> pd.DataFrame:
    weather = pd.read_csv(weather_csv_path)

    timestamp_column = None
    for candidate in ["timestamp", "time", "datetime", "reference_time", "valid_time", "Unnamed: 0"]:
        if candidate in weather.columns:
            timestamp_column = candidate
            break
    if timestamp_column is None:
        timestamp_column = weather.columns[0]

    weather = weather.rename(columns={timestamp_column: "timestamp"})
    weather["timestamp"] = pd.to_datetime(weather["timestamp"])

    for col in ["cglo", "ffam"]:
        if col in weather.columns:
            weather[col] = pd.to_numeric(weather[col], errors="coerce")

    keep_cols = ["timestamp"] + [c for c in ["cglo", "ffam"] if c in weather.columns]
    return weather[keep_cols].sort_values("timestamp").reset_index(drop=True)


def aggregate_community(df: pd.DataFrame) -> pd.DataFrame:
    result = df.copy()

    demand_cols = [c for c in result.columns if c.endswith("_demand_kw") and not c.startswith("community_")]
    generation_cols = [c for c in result.columns if c.endswith("_generation_kw") and not c.startswith("community_")]
    import_cols = [c for c in result.columns if c.endswith("_import_kw") and not c.startswith("community_")]
    export_cols = [c for c in result.columns if c.endswith("_export_kw") and not c.startswith("community_")]
    unserved_cols = [c for c in result.columns if c.endswith("_unserved_kw") and not c.startswith("community_")]
    soc_cols = [c for c in result.columns if c.endswith("_soc_kwh") and not c.startswith("community_")]
    charge_cols = [c for c in result.columns if c.endswith("_battery_charge_kw") and not c.startswith("community_")]
    discharge_cols = [c for c in result.columns if c.endswith("_battery_discharge_kw") and not c.startswith("community_")]

    for cols in [demand_cols, generation_cols, import_cols, export_cols, unserved_cols, soc_cols, charge_cols, discharge_cols]:
        if cols:
            result[cols] = result[cols].apply(pd.to_numeric, errors="coerce").fillna(0.0)

    result["community_demand_kw"] = result[demand_cols].sum(axis=1) if demand_cols else 0.0
    result["community_generation_kw"] = result[generation_cols].sum(axis=1) if generation_cols else 0.0
    result["community_internal_import_kw"] = result[import_cols].sum(axis=1) if import_cols else 0.0
    result["community_internal_export_kw"] = result[export_cols].sum(axis=1) if export_cols else 0.0
    # In der Simulation entspricht unserved_kw dem Bedarf, der nach internem Austausch
    # aus dem öffentlichen Netz gedeckt werden muss.
    result["community_public_grid_import_kw"] = result[unserved_cols].sum(axis=1) if unserved_cols else 0.0
    result["community_total_soc_kwh"] = result[soc_cols].sum(axis=1) if soc_cols else 0.0
    result["community_battery_charge_kw"] = result[charge_cols].sum(axis=1) if charge_cols else 0.0
    result["community_battery_discharge_kw"] = result[discharge_cols].sum(axis=1) if discharge_cols else 0.0

    return result


def build_daily_energy_table(df: pd.DataFrame) -> pd.DataFrame:
    plot_df = df.copy()
    plot_df["timestamp"] = pd.to_datetime(plot_df["timestamp"])

    plot_df["community_demand_kwh_step"] = _num_series(plot_df, "community_demand_kw") * DT_HOURS
    plot_df["community_generation_kwh_step"] = _num_series(plot_df, "community_generation_kw") * DT_HOURS
    plot_df["community_public_grid_import_kwh_step"] = _num_series(plot_df, "community_public_grid_import_kw") * DT_HOURS
    plot_df["community_battery_charge_kwh_step"] = _num_series(plot_df, "community_battery_charge_kw") * DT_HOURS
    plot_df["community_battery_discharge_kwh_step"] = _num_series(plot_df, "community_battery_discharge_kw") * DT_HOURS

    daily = (
        plot_df.set_index("timestamp")[[
            "community_demand_kwh_step",
            "community_generation_kwh_step",
            "community_public_grid_import_kwh_step",
            "community_battery_charge_kwh_step",
            "community_battery_discharge_kwh_step",
            "community_total_soc_kwh",
        ]]
        .resample("D")
        .agg({
            "community_demand_kwh_step": "sum",
            "community_generation_kwh_step": "sum",
            "community_public_grid_import_kwh_step": "sum",
            "community_battery_charge_kwh_step": "sum",
            "community_battery_discharge_kwh_step": "sum",
            "community_total_soc_kwh": "mean",
        })
    )

    return daily.rename(columns={
        "community_demand_kwh_step": "daily_demand_kwh",
        "community_generation_kwh_step": "daily_generation_kwh",
        "community_public_grid_import_kwh_step": "daily_public_grid_import_kwh",
        "community_battery_charge_kwh_step": "daily_battery_charge_kwh",
        "community_battery_discharge_kwh_step": "daily_battery_discharge_kwh",
        "community_total_soc_kwh": "avg_total_storage_kwh",
    })


def build_daily_weather_table(weather_df: pd.DataFrame | None) -> pd.DataFrame | None:
    if weather_df is None or weather_df.empty:
        return None

    weather = weather_df.copy()
    weather["timestamp"] = pd.to_datetime(weather["timestamp"])
    weather = weather.set_index("timestamp")

    agg_map: dict[str, str] = {}
    if "cglo" in weather.columns:
        agg_map["cglo"] = "mean"
    if "ffam" in weather.columns:
        agg_map["ffam"] = "mean"
    if not agg_map:
        return None

    daily = weather.resample("D").agg(agg_map)
    return daily.rename(columns={
        "cglo": "daily_avg_global_radiation_w_m2",
        "ffam": "daily_avg_wind_speed_m_s",
    })


def summarize_scenario(df: pd.DataFrame) -> dict[str, float]:
    demand_kw = _num_series(df, "community_demand_kw")
    generation_kw = _num_series(df, "community_generation_kw")
    grid_kw = _num_series(df, "community_public_grid_import_kw")
    battery_charge_kw = _num_series(df, "community_battery_charge_kw")
    battery_discharge_kw = _num_series(df, "community_battery_discharge_kw")

    total_demand_kwh = float((demand_kw * DT_HOURS).sum())
    total_generation_kwh = float((generation_kw * DT_HOURS).sum())
    total_public_grid_import_kwh = float((grid_kw * DT_HOURS).sum())
    total_battery_charge_kwh = float((battery_charge_kw * DT_HOURS).sum())
    total_battery_discharge_kwh = float((battery_discharge_kw * DT_HOURS).sum())
    autarky = 1 - (total_public_grid_import_kwh / total_demand_kwh) if total_demand_kwh > 0 else 0.0

    return {
        "Gesamtverbrauch [kWh]": total_demand_kwh,
        "Gesamterzeugung [kWh]": total_generation_kwh,
        "Öffentlicher Netzbezug [kWh]": total_public_grid_import_kwh,
        "Batterieladung [kWh]": total_battery_charge_kwh,
        "Batterieentladung [kWh]": total_battery_discharge_kwh,
        "Autarkiegrad [-]": float(autarky),
    }


def summary_as_dataframe(summary: dict[str, float]) -> pd.DataFrame:
    return pd.DataFrame({"Kennzahl": list(summary.keys()), "Wert": list(summary.values())})


def _format_de_number(value: float, decimals: int = 2) -> str:
    text = f"{value:,.{decimals}f}"
    return text.replace(",", "X").replace(".", ",").replace("X", ".")


def save_summary_txt(summary: dict[str, float], out_path: Path, *, scenario_name: str, start, end) -> None:
    start_ts = pd.Timestamp(start)
    end_ts = pd.Timestamp(end)
    lines = [
        "Zusammenfassung der Jahresauswertung",
        f"Szenario: {scenario_name}",
        f"Zeitraum: {start_ts:%d.%m.%Y %H:%M} bis {end_ts:%d.%m.%Y %H:%M}",
        "Einheit der Energiewerte: kWh",
        "",
        f"Gesamterzeugung: {_format_de_number(summary['Gesamterzeugung [kWh]'])}",
        f"Gesamtverbrauch: {_format_de_number(summary['Gesamtverbrauch [kWh]'])}",
        f"Öffentlicher Netzbezug: {_format_de_number(summary['Öffentlicher Netzbezug [kWh]'])}",
        f"Batterieladung: {_format_de_number(summary['Batterieladung [kWh]'])}",
        f"Batterieentladung: {_format_de_number(summary['Batterieentladung [kWh]'])}",
        f"Autarkiegrad: {_format_de_number(summary['Autarkiegrad [-]'] * 100)} %",
    ]
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _plot_weather_panel(ax, x_axis, weather_df: pd.DataFrame | None, *, title: str | None = None, daily_mode: bool = False) -> tuple[list, list, object | None]:
    if weather_df is None or weather_df.empty:
        ax.text(0.5, 0.5, "Keine Wetterdaten verfügbar", ha="center", va="center", transform=ax.transAxes)
        ax.set_ylabel("Wetterdaten", labelpad=6)
        if title:
            ax.set_title(title)
        _style_axis(ax)
        return [], [], None

    handles: list = []
    labels: list[str] = []

    if daily_mode and "daily_avg_global_radiation_w_m2" in weather_df.columns:
        label = "Mittlere tägliche Globalstrahlung"
        h = _plot_series(ax, x_axis, weather_df["daily_avg_global_radiation_w_m2"], label, linewidth=1.0)
        handles.append(h)
        labels.append(label)
    elif "cglo" in weather_df.columns:
        label = "Globalstrahlung"
        h = _plot_series(ax, x_axis, weather_df["cglo"], label, linewidth=1.0)
        handles.append(h)
        labels.append(label)

    ax.set_ylabel("Globalstrahlung [W/m²]", labelpad=6)
    if title:
        ax.set_title(title)
    _style_axis(ax)

    twin_ax = None
    if daily_mode and "daily_avg_wind_speed_m_s" in weather_df.columns or (not daily_mode and "ffam" in weather_df.columns):
        twin_ax = ax.twinx()
        if daily_mode and "daily_avg_wind_speed_m_s" in weather_df.columns:
            label = "Mittlere tägliche Windgeschwindigkeit"
            h = _plot_series(twin_ax, x_axis, weather_df["daily_avg_wind_speed_m_s"], label, linewidth=1.0)
            handles.append(h)
            labels.append(label)
        elif not daily_mode and "ffam" in weather_df.columns:
            label = "Windgeschwindigkeit"
            h = _plot_series(twin_ax, x_axis, weather_df["ffam"], label, linewidth=1.0)
            handles.append(h)
            labels.append(label)
        twin_ax.set_ylabel("Windgeschwindigkeit [m/s]", labelpad=10)
        twin_ax.grid(False)

    return handles, labels, twin_ax


def save_daily_energy_weather_plot(daily: pd.DataFrame, daily_weather: pd.DataFrame | None, out_path: Path) -> None:
    x = np.arange(len(daily))

    fig, (ax1, ax2) = plt.subplots(
        2,
        1,
        figsize=WORD_FIGSIZE_IN,
        sharex=True,
        gridspec_kw={"height_ratios": [3.0, 1.35]},
    )

    handles: list = []
    labels: list[str] = []
    for series, label in [
        (daily["daily_generation_kwh"], "Tägliche Stromerzeugung der Gemeinschaft"),
        (daily["daily_public_grid_import_kwh"], "Täglicher öffentlicher Netzbezug"),
        (daily["daily_demand_kwh"], "Täglicher Stromverbrauch der Gemeinschaft"),
    ]:
        h = _plot_series(ax1, x, series.to_numpy(), label, linewidth=1.0)
        handles.append(h)
        labels.append(label)

    ax1.set_title("Jahresauswertung der Energiegemeinschaft auf Tagesbasis")
    ax1.set_ylabel("Energie [kWh/Tag]", labelpad=6, fontsize=8)
    ax1.tick_params(axis="y", labelsize=7)
    ax1.set_ylim(0, _add_headroom(daily[["daily_demand_kwh", "daily_generation_kwh", "daily_public_grid_import_kwh"]].max().max()))
    _style_axis(ax1)

    weather_handles, weather_labels, weather_twin = _plot_weather_panel(
        ax2,
        x,
        daily_weather,
        title="Wetterdaten auf Tagesbasis",
        daily_mode=True,
    )
    # Im Jahresdiagramm sind linke und rechte Y-Achsenbeschriftung wegen der
    # kompakten Word-Breite kleiner gesetzt als im Detaildiagramm.
    ax2.yaxis.label.set_size(7)
    ax2.tick_params(axis="y", labelsize=7)
    if weather_twin is not None:
        weather_twin.yaxis.label.set_size(7)
        weather_twin.tick_params(axis="y", labelsize=7)
    ax2.set_xlabel("Zeit", fontsize=8)

    for axis in [ax1, ax2, weather_twin]:
        if axis is not None:
            _apply_uniform_year_axis(axis, daily.index)

    fig.subplots_adjust(left=0.15, right=0.84, top=0.91, bottom=0.20, hspace=0.18)
    _save_figure_sharp(fig, out_path)
    _save_vector_copies(fig, out_path)
    plt.close(fig)

    _save_combined_legend_image(
        handles + weather_handles,
        labels + weather_labels,
        out_path.with_name(out_path.stem + "_legend.png"),
    )


def _fixed_detail_window(df: pd.DataFrame) -> tuple[pd.Timestamp, pd.Timestamp]:
    timestamps = pd.to_datetime(df["timestamp"])
    tz = timestamps.dt.tz if not timestamps.empty else None
    if tz is not None:
        start = pd.Timestamp(FIXED_DETAIL_START_STR, tz=tz)
        end = pd.Timestamp(FIXED_DETAIL_END_STR, tz=tz)
    else:
        start = pd.Timestamp(FIXED_DETAIL_START_STR)
        end = pd.Timestamp(FIXED_DETAIL_END_STR)
    return start, end


def _slice_detail_window(df: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    detail = df[(df["timestamp"] >= start) & (df["timestamp"] < end)].copy()
    return detail if not detail.empty else df.copy()


def _detail_title_suffix(start: pd.Timestamp, end: pd.Timestamp) -> str:
    end_inclusive = end - pd.Timedelta(seconds=1)
    return f"({start:%d.%m.%Y} bis {end_inclusive:%d.%m.%Y})"


def save_battery_detail_plot(df: pd.DataFrame, out_path: Path, weather_df: pd.DataFrame | None = None) -> None:
    start, end = _fixed_detail_window(df)
    detail = _slice_detail_window(df, start, end)

    detail_weather = None
    if weather_df is not None and not weather_df.empty:
        weather_copy = weather_df.copy()
        weather_copy["timestamp"] = pd.to_datetime(weather_copy["timestamp"])
        detail_weather = weather_copy[(weather_copy["timestamp"] >= start) & (weather_copy["timestamp"] < end)].copy()

    fig, (ax1, ax2, ax3) = plt.subplots(
        3,
        1,
        figsize=DETAIL_FIGSIZE_IN,
        sharex=True,
        gridspec_kw={"height_ratios": [2.8, 1.35, 1.35]},
    )

    handles: list = []
    labels: list[str] = []
    for series, label in [
        (_num_series(detail, "community_demand_kw"), "Elektrischer Stromverbrauch der Gemeinschaft"),
        (_num_series(detail, "community_generation_kw"), "Elektrische Stromerzeugung der Gemeinschaft"),
        (_num_series(detail, "community_public_grid_import_kw"), "Öffentlicher Netzbezug"),
        (_num_series(detail, "community_battery_charge_kw"), "Ladeleistung der Batteriespeicher"),
        (_num_series(detail, "community_battery_discharge_kw"), "Entladeleistung der Batteriespeicher"),
    ]:
        h = _plot_series(ax1, detail["timestamp"], series, label, linewidth=1.0)
        handles.append(h)
        labels.append(label)

    ax1.set_title(f"Detailausschnitt der Energieflüsse und Wetterdaten {_detail_title_suffix(start, end)}")
    ax1.set_ylabel("Leistung [kW]", labelpad=6)
    ax1.set_ylim(0, _add_headroom(max([
        _num_series(detail, "community_demand_kw").max(),
        _num_series(detail, "community_generation_kw").max(),
        _num_series(detail, "community_public_grid_import_kw").max(),
        _num_series(detail, "community_battery_charge_kw").max(),
        _num_series(detail, "community_battery_discharge_kw").max(),
    ]), fallback=1.0))
    _style_axis(ax1)

    storage_label = "Gesamtspeicherinhalt"
    storage_handle = _plot_series(ax2, detail["timestamp"], _num_series(detail, "community_total_soc_kwh"), storage_label, linewidth=1.0)
    ax2.set_ylabel("Speicher [kWh]", labelpad=6)
    ax2.set_ylim(0, _add_headroom(_num_series(detail, "community_total_soc_kwh").max(), fallback=1.0))
    _style_axis(ax2)

    weather_handles, weather_labels, weather_twin = _plot_weather_panel(ax3, detail["timestamp"], detail_weather, daily_mode=False)
    # Äußere Y-Achsenbeschriftungen im Detailausschnitt kleiner setzen,
    # damit sie wie im Jahresdiagramm kompakter wirken.
    ax3.yaxis.label.set_size(7)
    ax3.tick_params(axis="y", labelsize=7)
    if weather_twin is not None:
        weather_twin.yaxis.label.set_size(7)
        weather_twin.tick_params(axis="y", labelsize=7)
    ax3.set_xlabel("Zeit")

    for axis in [ax1, ax2, ax3, weather_twin]:
        if axis is not None:
            _apply_detail_date_axis(axis, start, end)

    fig.autofmt_xdate(rotation=45, ha="right")
    fig.subplots_adjust(left=0.15, right=0.84, top=0.92, bottom=0.18, hspace=0.22)
    _save_figure_sharp(fig, out_path)
    _save_vector_copies(fig, out_path)
    plt.close(fig)

    _save_combined_legend_image(
        handles + [storage_handle] + weather_handles,
        labels + [storage_label] + weather_labels,
        out_path.with_name(out_path.stem + "_legend.png"),
    )


def build_detail_period_daily_table(df: pd.DataFrame) -> pd.DataFrame:
    start, end = _fixed_detail_window(df)
    detail = _slice_detail_window(df, start, end).copy()
    detail["timestamp"] = pd.to_datetime(detail["timestamp"])

    detail["community_demand_kwh_step"] = _num_series(detail, "community_demand_kw") * DT_HOURS
    detail["community_generation_kwh_step"] = _num_series(detail, "community_generation_kw") * DT_HOURS
    detail["community_public_grid_import_kwh_step"] = _num_series(detail, "community_public_grid_import_kw") * DT_HOURS
    detail["community_battery_charge_kwh_step"] = _num_series(detail, "community_battery_charge_kw") * DT_HOURS
    detail["community_battery_discharge_kwh_step"] = _num_series(detail, "community_battery_discharge_kw") * DT_HOURS

    daily = (
        detail.set_index("timestamp")[[
            "community_demand_kwh_step",
            "community_generation_kwh_step",
            "community_public_grid_import_kwh_step",
            "community_battery_charge_kwh_step",
            "community_battery_discharge_kwh_step",
        ]]
        .resample("D")
        .sum()
        .rename(columns={
            "community_demand_kwh_step": "Gesamtverbrauch [kWh]",
            "community_generation_kwh_step": "Gesamterzeugung [kWh]",
            "community_public_grid_import_kwh_step": "Öffentlicher Netzbezug [kWh]",
            "community_battery_charge_kwh_step": "Batterieladung [kWh]",
            "community_battery_discharge_kwh_step": "Batterieentladung [kWh]",
        })
    )

    daily["Autarkiegrad [-]"] = np.where(
        daily["Gesamtverbrauch [kWh]"] > 0,
        1 - daily["Öffentlicher Netzbezug [kWh]"] / daily["Gesamtverbrauch [kWh]"],
        0.0,
    )
    daily.index.name = "Datum"
    return daily


def _build_detail_total_from_daily(daily_detail: pd.DataFrame) -> dict[str, float]:
    total_demand = float(daily_detail["Gesamtverbrauch [kWh]"].sum())
    total_generation = float(daily_detail["Gesamterzeugung [kWh]"].sum())
    total_grid = float(daily_detail["Öffentlicher Netzbezug [kWh]"].sum())
    total_charge = float(daily_detail["Batterieladung [kWh]"].sum())
    total_discharge = float(daily_detail["Batterieentladung [kWh]"].sum())
    autarky = 1 - (total_grid / total_demand) if total_demand > 0 else 0.0
    return {
        "Gesamtverbrauch [kWh]": total_demand,
        "Gesamterzeugung [kWh]": total_generation,
        "Öffentlicher Netzbezug [kWh]": total_grid,
        "Batterieladung [kWh]": total_charge,
        "Batterieentladung [kWh]": total_discharge,
        "Autarkiegrad [-]": float(autarky),
    }


def save_detail_period_summary_files(df: pd.DataFrame, out_dir: Path, *, scenario_name: str) -> None:
    daily_detail = build_detail_period_daily_table(df)
    total_summary = _build_detail_total_from_daily(daily_detail)
    start, end = _fixed_detail_window(df)
    end_inclusive = end - pd.Timedelta(days=1)

    csv_rows = []
    total_row = {"Zeitraum": "Gesamt (3 Tage)"}
    total_row.update(total_summary)
    csv_rows.append(total_row)

    for day, row in daily_detail.iterrows():
        row_dict = {"Zeitraum": pd.Timestamp(day).strftime("%d.%m.%Y")}
        for col in daily_detail.columns:
            row_dict[col] = float(row[col])
        csv_rows.append(row_dict)

    detail_csv = pd.DataFrame(csv_rows)
    detail_csv.to_csv(out_dir / "community_detail_3tage_summary.csv", index=False)

    lines = [
        "Zusammenfassung des Detailzeitraums",
        f"Szenario: {scenario_name}",
        f"Zeitraum: {start:%d.%m.%Y} bis {end_inclusive:%d.%m.%Y}",
        "Einheit der Energiewerte: kWh",
        "",
        "Gesamt über den 3-Tage-Zeitraum:",
        f"  Gesamterzeugung: {_format_de_number(total_summary['Gesamterzeugung [kWh]'])}",
        f"  Gesamtverbrauch: {_format_de_number(total_summary['Gesamtverbrauch [kWh]'])}",
        f"  Öffentlicher Netzbezug: {_format_de_number(total_summary['Öffentlicher Netzbezug [kWh]'])}",
        f"  Batterieladung: {_format_de_number(total_summary['Batterieladung [kWh]'])}",
        f"  Batterieentladung: {_format_de_number(total_summary['Batterieentladung [kWh]'])}",
        f"  Autarkiegrad: {_format_de_number(total_summary['Autarkiegrad [-]'] * 100)} %",
        "",
        "Einzeltage:",
    ]

    for day, row in daily_detail.iterrows():
        lines.extend([
            f"{pd.Timestamp(day):%d.%m.%Y}",
            f"  Gesamterzeugung: {_format_de_number(float(row['Gesamterzeugung [kWh]']))}",
            f"  Gesamtverbrauch: {_format_de_number(float(row['Gesamtverbrauch [kWh]']))}",
            f"  Öffentlicher Netzbezug: {_format_de_number(float(row['Öffentlicher Netzbezug [kWh]']))}",
            f"  Batterieladung: {_format_de_number(float(row['Batterieladung [kWh]']))}",
            f"  Batterieentladung: {_format_de_number(float(row['Batterieentladung [kWh]']))}",
            f"  Autarkiegrad: {_format_de_number(float(row['Autarkiegrad [-]']) * 100)} %",
            "",
        ])

    (out_dir / "community_detail_3tage_summary.txt").write_text("\n".join(lines), encoding="utf-8")


def create_scalable_plots(
    csv_path: str | Path,
    output_dir: str | Path = "outputs/plots_scalable",
    weather_csv_path: str | Path | None = None,
    *,
    clean_output_dir: bool = True,
) -> None:
    out_dir = Path(output_dir)
    if clean_output_dir:
        _clean_output_dir(out_dir)
    else:
        out_dir.mkdir(parents=True, exist_ok=True)

    csv_path = Path(csv_path)
    scenario_name = csv_path.parent.name
    df = aggregate_community(load_results(csv_path))
    daily = build_daily_energy_table(df)

    resolved_weather_csv = _resolve_weather_csv_path(csv_path, weather_csv_path)
    weather_df = load_weather(resolved_weather_csv) if resolved_weather_csv is not None else None
    daily_weather = build_daily_weather_table(weather_df)

    df.to_csv(out_dir / "results_with_community_columns.csv", index=False)
    daily.to_csv(out_dir / "community_daily_metrics.csv")
    if daily_weather is not None:
        daily_weather.to_csv(out_dir / "community_daily_weather_metrics.csv")

    save_daily_energy_weather_plot(daily, daily_weather, out_dir / "community_year_energy_weather_daily.png")
    save_battery_detail_plot(df, out_dir / "community_battery_detail_peak_period.png", weather_df=weather_df)

    summary = summarize_scenario(df)
    summary_as_dataframe(summary).to_csv(out_dir / "community_summary.csv", index=False)
    save_summary_txt(
        summary,
        out_dir / "community_summary.txt",
        scenario_name=scenario_name,
        start=df["timestamp"].min(),
        end=df["timestamp"].max(),
    )
    save_detail_period_summary_files(df, out_dir, scenario_name=scenario_name)

    print(f"Jahresauswertung gespeichert in: {out_dir}")


def save_combined_detail_summary_for_existing_scenarios(outputs_root: str | Path | None = None) -> Path | None:
    """Erstellt eine einfache TXT-Datei mit den wichtigsten Kennwerten aller vorhandenen Szenarien für den 3-Tage-Detailzeitraum."""
    root = Path(outputs_root) if outputs_root is not None else Path(__file__).resolve().parent
    scenario_rows: list[tuple[str, dict[str, float], pd.DataFrame, pd.Timestamp, pd.Timestamp]] = []

    for results_csv in sorted(root.glob("*/results.csv")):
        scenario_dir = results_csv.parent
        if scenario_dir.name in {"vergleich_output", "plots", "plots_scalable", "__pycache__"}:
            continue
        df = aggregate_community(load_results(results_csv))
        daily_detail = build_detail_period_daily_table(df)
        total_summary = _build_detail_total_from_daily(daily_detail)
        start, end = _fixed_detail_window(df)
        scenario_rows.append((scenario_dir.name, total_summary, daily_detail, start, end))

    if not scenario_rows:
        return None

    order = {"no_bat": 0, "base_case": 1, "2x_bat": 2}
    scenario_rows.sort(key=lambda row: (order.get(row[0], 99), row[0]))

    old_year_summary = root / "jahreszusammenfassung_szenarien.txt"
    if old_year_summary.exists():
        old_year_summary.unlink()

    lines = [
        "Zusammenfassung des 3-Tage-Detailzeitraums aller Szenarien",
        "Einheit der Energiewerte: kWh",
        "",
    ]

    for scenario_name, total_summary, daily_detail, start, end in scenario_rows:
        end_inclusive = end - pd.Timedelta(days=1)
        lines.extend([
            f"Szenario: {scenario_name}",
            f"Zeitraum: {pd.Timestamp(start):%d.%m.%Y} bis {pd.Timestamp(end_inclusive):%d.%m.%Y}",
            f"  Gesamterzeugung (3 Tage): {_format_de_number(total_summary['Gesamterzeugung [kWh]'])}",
            f"  Gesamtverbrauch (3 Tage): {_format_de_number(total_summary['Gesamtverbrauch [kWh]'])}",
            f"  Öffentlicher Netzbezug (3 Tage): {_format_de_number(total_summary['Öffentlicher Netzbezug [kWh]'])}",
            f"  Batterieladung (3 Tage): {_format_de_number(total_summary['Batterieladung [kWh]'])}",
            f"  Batterieentladung (3 Tage): {_format_de_number(total_summary['Batterieentladung [kWh]'])}",
            f"  Autarkiegrad (3 Tage): {_format_de_number(total_summary['Autarkiegrad [-]'] * 100)} %",
            "  Einzeltage:",
        ])
        for day, row in daily_detail.iterrows():
            lines.extend([
                f"    {pd.Timestamp(day):%d.%m.%Y}",
                f"      Erzeugung: {_format_de_number(float(row['Gesamterzeugung [kWh]']))}",
                f"      Verbrauch: {_format_de_number(float(row['Gesamtverbrauch [kWh]']))}",
                f"      Öffentlicher Netzbezug: {_format_de_number(float(row['Öffentlicher Netzbezug [kWh]']))}",
                f"      Batterieladung: {_format_de_number(float(row['Batterieladung [kWh]']))}",
                f"      Batterieentladung: {_format_de_number(float(row['Batterieentladung [kWh]']))}",
                f"      Autarkiegrad: {_format_de_number(float(row['Autarkiegrad [-]']) * 100)} %",
            ])
        lines.append("")

    out_path = root / "zusammenfassung_3_tage_szenarien.txt"
    out_path.write_text("\n".join(lines), encoding="utf-8")
    return out_path


def create_plots_for_all_existing_scenarios(outputs_root: str | Path | None = None) -> list[Path]:
    root = Path(outputs_root) if outputs_root is not None else Path(__file__).resolve().parent
    created: list[Path] = []
    for results_csv in sorted(root.glob("*/results.csv")):
        scenario_dir = results_csv.parent
        if scenario_dir.name in {"vergleich_output", "plots", "plots_scalable", "__pycache__"}:
            continue
        weather_csv = scenario_dir / "weather_data.csv"
        create_scalable_plots(
            results_csv,
            scenario_dir / "plots",
            weather_csv_path=weather_csv if weather_csv.exists() else None,
            clean_output_dir=True,
        )
        created.append(scenario_dir / "plots")
    save_combined_detail_summary_for_existing_scenarios(root)
    return created


if __name__ == "__main__":
    created_dirs = create_plots_for_all_existing_scenarios()
    if not created_dirs:
        default_results = Path(__file__).resolve().parents[1] / "outputs" / "results.csv"
        if default_results.exists():
            create_scalable_plots(default_results, default_results.parent / "plots")
        else:
            print("Keine vorhandenen Szenario-Ergebnisdateien gefunden.")
