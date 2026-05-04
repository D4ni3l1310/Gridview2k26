import json
from pathlib import Path

from simulation.engine import SimulationEngine
from models.community import Community
from data.weather_loader import GeoSphereWeatherLoader
from data.load_profile import LoadProfileManager
from outputs.visualization_scalable import create_scalable_plots, save_combined_detail_summary_for_existing_scenarios

# Standardmäßig werden alle Szenarien im Ordner scenarios ausgewertet.
# Falls nur ein einzelnes Szenario gerechnet werden soll, hier z. B. setzen:
# SCENARIO_FILES = [Path("scenarios/base_case.json")]
SCENARIO_FILES = sorted(Path("scenarios").glob("*.json"))

WEATHER_STATION_ID = "6102"
WEATHER_START = "2025-04-14T00:00:00Z"
WEATHER_END = "2026-04-14T23:50:00Z"
WEATHER_PARAMETERS = ["cglo", "ffam"]
TIMESTEP_MINUTES = 10


def run_scenario(scenario_path: Path, weather_df, profile_manager: LoadProfileManager, output_root: Path) -> None:
    scenario_name = scenario_path.stem
    scenario_output_dir = output_root / scenario_name
    scenario_output_dir.mkdir(parents=True, exist_ok=True)

    weather_csv_path = scenario_output_dir / "weather_data.csv"
    weather_df.to_csv(weather_csv_path, index=True)
    print(f"Wetterdaten gespeichert unter: {weather_csv_path.resolve()}")

    with open(scenario_path, "r", encoding="utf-8") as f:
        scenario_dict = json.load(f)

    community = Community.from_scenario(
        scenario_dict,
        profile_manager=profile_manager,
    )

    engine = SimulationEngine(
        community=community,
        weather_df=weather_df,
        timestep_minutes=TIMESTEP_MINUTES,
    )

    results = engine.run()
    results_csv_path = scenario_output_dir / "results.csv"
    results.to_csv(results_csv_path, index=False)
    print(f"Simulationsergebnisse gespeichert unter: {results_csv_path.resolve()}")

    create_scalable_plots(
        results_csv_path,
        scenario_output_dir / "plots",
        weather_csv_path=weather_csv_path,
        clean_output_dir=True,
    )


def main() -> None:
    if not SCENARIO_FILES:
        raise FileNotFoundError("Keine Szenario-Dateien unter 'scenarios/*.json' gefunden.")

    weather_loader = GeoSphereWeatherLoader()
    weather_df = weather_loader.load(
        station_id=WEATHER_STATION_ID,
        start=WEATHER_START,
        end=WEATHER_END,
        parameters=WEATHER_PARAMETERS,
    )

    output_root = Path("outputs")
    output_root.mkdir(parents=True, exist_ok=True)
    profile_manager = LoadProfileManager()

    for scenario_path in SCENARIO_FILES:
        print(f"\n--- Starte Szenario: {scenario_path.stem} ---")
        run_scenario(scenario_path, weather_df, profile_manager, output_root)

    combined_summary = save_combined_detail_summary_for_existing_scenarios(output_root)
    if combined_summary is not None:
        print(f"3-Tage-Zusammenfassung gespeichert unter: {combined_summary.resolve()}")


if __name__ == "__main__":
    main()
