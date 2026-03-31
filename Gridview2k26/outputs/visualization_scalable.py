from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

DT_HOURS = 10 / 60


def _num_series(df: pd.DataFrame, col: str) -> pd.Series:
    if col in df.columns:
        return pd.to_numeric(df[col], errors="coerce").fillna(0.0)
    return pd.Series(0.0, index=df.index, dtype=float)


def load_results(csv_path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    return df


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
    result["community_public_grid_import_kw"] = result[unserved_cols].sum(axis=1) if unserved_cols else 0.0
    result["community_total_soc_kwh"] = result[soc_cols].sum(axis=1) if soc_cols else 0.0
    result["community_battery_charge_kw"] = result[charge_cols].sum(axis=1) if charge_cols else 0.0
    result["community_battery_discharge_kw"] = result[discharge_cols].sum(axis=1) if discharge_cols else 0.0

    return result


def summarize_scenario(df: pd.DataFrame) -> pd.DataFrame:
    demand_kw = _num_series(df, "community_demand_kw")
    generation_kw = _num_series(df, "community_generation_kw")
    grid_kw = _num_series(df, "community_public_grid_import_kw")
    battery_charge_kw = _num_series(df, "community_battery_charge_kw")
    battery_discharge_kw = _num_series(df, "community_battery_discharge_kw")

    total_demand_kwh = (demand_kw * DT_HOURS).sum()
    total_generation_kwh = (generation_kw * DT_HOURS).sum()
    total_public_grid_import_kwh = (grid_kw * DT_HOURS).sum()
    total_battery_charge_kwh = (battery_charge_kw * DT_HOURS).sum()
    total_battery_discharge_kwh = (battery_discharge_kw * DT_HOURS).sum()

    autarky = 0.0
    if total_demand_kwh > 0:
        autarky = 1 - (total_public_grid_import_kwh / total_demand_kwh)

    summary = pd.DataFrame({
        "Kennzahl": [
            "Gesamtverbrauch [kWh]",
            "Gesamterzeugung [kWh]",
            "Öffentlicher Netzbezug [kWh]",
            "Batterieladung [kWh]",
            "Batterieabgabe [kWh]",
            "Autarkiegrad [-]",
        ],
        "Wert": [
            total_demand_kwh,
            total_generation_kwh,
            total_public_grid_import_kwh,
            total_battery_charge_kwh,
            total_battery_discharge_kwh,
            autarky,
        ],
    })

    return summary


def save_summary_csv(summary_df: pd.DataFrame, out_path: Path) -> None:
    summary_df.to_csv(out_path, index=False)


def save_community_power_plot(df: pd.DataFrame, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(14, 6))

    ax.plot(df["timestamp"], _num_series(df, "community_demand_kw"), label="Community-Verbrauch")
    ax.plot(df["timestamp"], _num_series(df, "community_generation_kw"), label="Community-Erzeugung")
    ax.plot(df["timestamp"], _num_series(df, "community_public_grid_import_kw"), label="Öffentlicher Netzbezug")

    ax.set_title("Community: Verbrauch, Erzeugung und externer Netzbezug")
    ax.set_xlabel("Zeit")
    ax.set_ylabel("Leistung [kW]")
    ax.grid(True)
    ax.legend()

    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def save_daily_energy_plot(df: pd.DataFrame, out_path: Path) -> None:
    plot_df = df.copy()
    plot_df["timestamp"] = pd.to_datetime(plot_df["timestamp"])

    plot_df["community_demand_kwh_step"] = _num_series(plot_df, "community_demand_kw") * DT_HOURS
    plot_df["community_generation_kwh_step"] = _num_series(plot_df, "community_generation_kw") * DT_HOURS
    plot_df["community_public_grid_import_kwh_step"] = _num_series(plot_df, "community_public_grid_import_kw") * DT_HOURS

    daily = (
        plot_df.set_index("timestamp")[
            [
                "community_demand_kwh_step",
                "community_generation_kwh_step",
                "community_public_grid_import_kwh_step",
            ]
        ]
        .resample("D")
        .sum()
    )

    fig, ax = plt.subplots(figsize=(14, 6))
    ax.plot(daily.index, daily["community_demand_kwh_step"], label="Tagesverbrauch")
    ax.plot(daily.index, daily["community_generation_kwh_step"], label="Tageserzeugung")
    ax.plot(daily.index, daily["community_public_grid_import_kwh_step"], label="Täglicher Netzbezug")

    ax.set_title("Community: tägliche Energiemengen")
    ax.set_xlabel("Zeit")
    ax.set_ylabel("Energie [kWh/Tag]")
    ax.grid(True)
    ax.legend()

    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def save_battery_usage_plot(df: pd.DataFrame, out_path: Path) -> None:
    fig, ax1 = plt.subplots(figsize=(14, 6))

    ax1.plot(df["timestamp"], _num_series(df, "community_battery_discharge_kw"), label="Batterieabgabe")
    ax1.plot(df["timestamp"], _num_series(df, "community_battery_charge_kw"), label="Batterieladung")
    ax1.plot(df["timestamp"], _num_series(df, "community_public_grid_import_kw"), label="Öffentlicher Netzbezug")

    ax1.set_title("Community: Batterienutzung und externer Netzbezug")
    ax1.set_xlabel("Zeit")
    ax1.set_ylabel("Leistung [kW]")
    ax1.grid(True)

    ax2 = ax1.twinx()
    ax2.plot(df["timestamp"], _num_series(df, "community_total_soc_kwh"), linestyle="--", label="Gesamt-SoC")
    ax2.set_ylabel("Speicherinhalt [kWh]")

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper right")

    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def create_scalable_plots(csv_path: str | Path, output_dir: str | Path = "outputs/plots_scalable") -> None:
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = load_results(csv_path)
    df = aggregate_community(df)

    df.to_csv(out_dir / "results_with_community_columns.csv", index=False)

    save_community_power_plot(df, out_dir / "community_power_balance.png")
    save_daily_energy_plot(df, out_dir / "community_daily_energy.png")
    save_battery_usage_plot(df, out_dir / "community_battery_usage.png")
    save_summary_csv(summarize_scenario(df), out_dir / "community_summary.csv")

    print(f"Skalierbare Plots gespeichert in: {out_dir}")