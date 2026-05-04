
from __future__ import annotations
from pathlib import Path
import pandas as pd
import numpy as np

class DigitizedLoadProfile:
    def __init__(self, csv_path: str | Path):
        self.csv_path = Path(csv_path)
        self.df = pd.read_csv(self.csv_path)

    def weights_for_day(self, is_weekend: bool) -> np.ndarray:
        col = "weekend_weight" if is_weekend else "weekday_weight"
        return self.df[col].to_numpy(dtype=float)

    def shape_for_day(self, is_weekend: bool) -> np.ndarray:
        col = "weekend_shape_mean1" if is_weekend else "weekday_shape_mean1"
        return self.df[col].to_numpy(dtype=float)

    def power_series_from_daily_kwh(self, daily_kwh: float, is_weekend: bool, dt_hours: float = 10/60) -> np.ndarray:
        weights = self.weights_for_day(is_weekend)
        return daily_kwh * weights / dt_hours

    def power_series_from_annual_kwh(self, annual_kwh: float, date, dt_hours: float = 10/60) -> np.ndarray:
        is_weekend = pd.Timestamp(date).dayofweek >= 5
        n_days = 366 if pd.Timestamp(date).is_leap_year else 365
        daily_kwh = annual_kwh / n_days
        return self.power_series_from_daily_kwh(daily_kwh, is_weekend=is_weekend, dt_hours=dt_hours)


PROFILE_FILES = {
    1: "profile_01_wohnung_abendspitzenverbrauch.csv",
    2: "profile_02_wohnung_hohe_mittagsspitze.csv",
    3: "profile_03_wohnung_werktag_abend_wochenende_mittag.csv",
    4: "profile_04_kleines_haus_morgen_abend_wochenende_tag.csv",
    5: "profile_05_kleines_haus_werktag_mittag_abend_wochenende_mittag.csv",
    6: "profile_06_kleines_haus_werktag_mittag_abend_wochenende_abend.csv",
    7: "profile_07_haus_gleiche_mittag_und_abendspitze.csv",
    8: "profile_08_haus_hohe_mittagsspitze_maessige_abendspitze.csv",
    9: "profile_09_haus_werktag_mittag_abend_wochenende_abend.csv",
}

def load_profile(profile_id: int, base_dir: str | Path = ".") -> DigitizedLoadProfile:
    base_dir = Path(base_dir)
    return DigitizedLoadProfile(base_dir / PROFILE_FILES[profile_id])
