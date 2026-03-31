import json
from pathlib import Path

from simulation.engine import SimulationEngine
from models.community import Community
from data.weather_loader import GeoSphereWeatherLoader
from data.load_profile import LoadProfileManager


def main():
    weather_loader = GeoSphereWeatherLoader()

    weather_df = weather_loader.load(
        station_id="6102",
        start="2026-03-01T00:00:00Z",
        end="2026-03-15T23:50:00Z",
        parameters=["cglo", "ffam"]
    )

    output_dir = Path("outputs")
    output_dir.mkdir(parents=True, exist_ok=True)

    weather_df.to_csv(output_dir / "weather_data.csv", index=True)
    print(f"Wetterdaten gespeichert unter: {(output_dir / 'weather_data.csv').resolve()}")

    profile_manager = LoadProfileManager()

    with open("scenarios/base_case.json", "r", encoding="utf-8") as f:
        scenario_dict = json.load(f)

    community = Community.from_scenario(
        scenario_dict,
        profile_manager=profile_manager
    )

    engine = SimulationEngine(
        community=community,
        weather_df=weather_df,
        timestep_minutes=10
    )

    results = engine.run()
    results.to_csv(output_dir / "results.csv", index=False)
    print(f"Simulationsergebnisse gespeichert unter: {(output_dir / 'results.csv').resolve()}")

    from outputs.visualization_scalable import create_scalable_plots
    create_scalable_plots(output_dir / "results.csv", output_dir / "plots_scalable")


if __name__ == "__main__":
    main()