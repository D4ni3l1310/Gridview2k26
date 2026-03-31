from __future__ import annotations

from pathlib import Path
import pandas as pd


class LoadProfile:
    def __init__(self, workday_series: pd.Series, weekend_series: pd.Series, annual_consumption_kwh_estimate: float = 0.0):
        self.workday_series = workday_series.sort_index()
        self.weekend_series = weekend_series.sort_index()
        self.annual_consumption_kwh_estimate = float(annual_consumption_kwh_estimate)

    def value_at(self, timestamp):
        timestamp = pd.Timestamp(timestamp)

        if timestamp.tz is None:
            timestamp = timestamp.tz_localize("UTC")
        else:
            timestamp = timestamp.tz_convert("UTC")

        slot_time = timestamp.strftime("%H:%M")
        is_weekend = timestamp.weekday() >= 5
        series = self.weekend_series if is_weekend else self.workday_series

        matching_values = series[series.index.strftime("%H:%M") == slot_time]
        if not matching_values.empty:
            return float(matching_values.iloc[0])

        return 0.0


class LoadProfileManager:
    def __init__(self, profile_dir="data/econtrol_profiles"):
        self.profile_dir = Path(profile_dir)
        self.summary_df = self._load_summary_if_available()

    def get_profile(self, weekday_profile: int, weekend_profile: int | None = None):
        weekend_profile = weekday_profile if weekend_profile is None else weekend_profile

        workday_series = self._load_profile_series(profile_number=weekday_profile, column_name="workday_kw")
        weekend_series = self._load_profile_series(profile_number=weekend_profile, column_name="weekend_kw")

        dt_hours = 10 / 60
        annual_consumption_kwh_estimate = (
            workday_series.sum() * dt_hours * 261
            + weekend_series.sum() * dt_hours * 104
        )

        return LoadProfile(
            workday_series=workday_series,
            weekend_series=weekend_series,
            annual_consumption_kwh_estimate=annual_consumption_kwh_estimate,
        )

    def _profile_csv_path(self, profile_number: int) -> Path:
        if not 1 <= int(profile_number) <= 9:
            raise ValueError(f"Profilnummer muss zwischen 1 und 9 liegen, erhalten: {profile_number}")
        return self.profile_dir / f"HH-MLP-{int(profile_number):02d}_10min.csv"

    def _load_profile_series(self, profile_number: int, column_name: str) -> pd.Series:
        csv_path = self._profile_csv_path(profile_number)
        if not csv_path.exists():
            raise FileNotFoundError(
                f"Lastprofil-Datei nicht gefunden: {csv_path}\n"
                f"Lege die neuen E-Control-CSV-Dateien in '{self.profile_dir}' ab."
            )

        df = pd.read_csv(csv_path)
        expected_cols = {"time", "workday_kw", "weekend_kw"}
        missing = expected_cols - set(df.columns)
        if missing:
            raise ValueError(f"{csv_path} enthält nicht die erwarteten Spalten. Fehlend: {missing}")

        values = df[column_name].astype(float)
        index = pd.date_range(
            start="2025-01-01 00:00:00",
            periods=len(df),
            freq="10min",
            tz="UTC"
        )
        return pd.Series(values.values, index=index)

    def _load_summary_if_available(self):
        summary_path = self.profile_dir / "profile_summary.csv"
        if summary_path.exists():
            return pd.read_csv(summary_path)
        return None