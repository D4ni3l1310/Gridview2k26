from __future__ import annotations

from bisect import bisect_right
from math import isnan


class Generator:
    def __init__(self, name: str, installed_power_kw: float):
        self.name = name
        self.installed_power_kw = float(installed_power_kw)

    def power_at(self, timestamp, weather_row) -> float:
        raise NotImplementedError("Subklassen müssen power_at() implementieren.")

    @staticmethod
    def _read_weather_value(weather_row, *keys, default=0.0) -> float:
        for key in keys:
            if key in weather_row:
                value = weather_row[key]
                if value is None:
                    continue
                try:
                    value = float(value)
                except (TypeError, ValueError):
                    continue
                if isnan(value):
                    continue
                return value
        return float(default)


class PVGenerator(Generator):
    """
    Sehr einfaches PV-Modell.

    Erwartet globale Strahlung in W/m², z. B. Spalte cglo.
    power = installed_power_kw * (irradiance / 1000) * performance_ratio
    """

    def __init__(self, installed_power_kw: float, performance_ratio: float = 0.85, irradiance_key: str = 'cglo'):
        super().__init__('PV', installed_power_kw)
        self.performance_ratio = float(performance_ratio)
        self.irradiance_key = irradiance_key

    def power_at(self, timestamp, weather_row) -> float:
        irradiance = self._read_weather_value(
            weather_row,
            self.irradiance_key,
            'global_radiation',
            'ghi',
            default=0.0
        )
        irradiance = max(0.0, min(irradiance, 1200.0))
        return max(0.0, self.installed_power_kw * (irradiance / 1000.0) * self.performance_ratio)


class WindGenerator(Generator):
    """
    Windgenerator mit zwei Modi:
    1) Standard: vereinfachte kubische Kennlinie
    2) Produktspezifisch: lineare Interpolation zwischen Stützpunkten einer Power Curve

    Erwartet mittlere Windgeschwindigkeit in m/s, z. B. ffam.
    """

    def __init__(
        self,
        installed_power_kw: float,
        cut_in_ms: float = 3.0,
        rated_speed_ms: float = 12.0,
        cut_out_ms: float = 25.0,
        wind_speed_key: str = 'ffam',
        power_curve_points: list[list[float]] | None = None,
        name: str = 'Wind',
    ):
        super().__init__(name, installed_power_kw)
        self.cut_in_ms = float(cut_in_ms)
        self.rated_speed_ms = float(rated_speed_ms)
        self.cut_out_ms = float(cut_out_ms)
        self.wind_speed_key = wind_speed_key
        self.power_curve_points = self._normalize_points(power_curve_points or [])

    @staticmethod
    def _normalize_points(points):
        normalized = []
        for pair in points:
            if len(pair) != 2:
                raise ValueError(f'Ungültiger Kennlinienpunkt: {pair}')
            v_ms, power_kw = pair
            normalized.append((float(v_ms), float(power_kw)))
        normalized.sort(key=lambda item: item[0])
        return normalized

    def _power_from_curve(self, v: float) -> float:
        points = self.power_curve_points
        if not points:
            return None

        if v >= self.cut_out_ms:
            return 0.0
        if v < points[0][0]:
            return 0.0
        if v >= points[-1][0]:
            return max(0.0, points[-1][1])

        speeds = [item[0] for item in points]
        idx = bisect_right(speeds, v)
        v0, p0 = points[idx - 1]
        v1, p1 = points[idx]

        if abs(v1 - v0) < 1e-12:
            return max(0.0, p1)

        frac = (v - v0) / (v1 - v0)
        return max(0.0, p0 + frac * (p1 - p0))

    def power_at(self, timestamp, weather_row) -> float:
        v = self._read_weather_value(
            weather_row,
            self.wind_speed_key,
            'wind_speed',
            'windspeed',
            default=0.0
        )

        curve_power = self._power_from_curve(v)
        if curve_power is not None:
            return curve_power

        if v < self.cut_in_ms or v >= self.cut_out_ms:
            return 0.0
        if v >= self.rated_speed_ms:
            return self.installed_power_kw

        ratio = (v - self.cut_in_ms) / (self.rated_speed_ms - self.cut_in_ms)
        return max(0.0, self.installed_power_kw * (ratio ** 3))
