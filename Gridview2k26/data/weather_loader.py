import requests
import pandas as pd
from io import StringIO
from pathlib import Path


class GeoSphereWeatherLoader:
    BASE = "https://dataset.api.hub.geosphere.at/v1/station/historical/klima-v2-10min"
    META = BASE + "/metadata"

    def fetch_metadata(self) -> dict:
        response = requests.get(self.META, timeout=30)
        response.raise_for_status()
        return response.json()

    def load(self, station_id: str, start: str, end: str, parameters=None) -> pd.DataFrame:
        if parameters is None:
            raise ValueError("Bitte parameters explizit aus dem Metadata-Endpunkt übernehmen.")

        params = {
            "station_ids": station_id,
            "parameters": parameters,
            "start": start,
            "end": end,
            "output_format": "csv"
        }

        response = requests.get(self.BASE, params=params, timeout=60)

        if not response.ok:
            print("Status:", response.status_code)
            print("URL:", response.url)
            print("Antwort:", response.text)

        response.raise_for_status()

        df = pd.read_csv(StringIO(response.text), sep=",")

        print("Geladene Spalten:", df.columns.tolist())

        for col in ["timestamp", "time", "reference_time", "valid_time"]:
            if col in df.columns:
                df[col] = pd.to_datetime(df[col], utc=True)
                df = df.set_index(col).sort_index()
                break

        print(f"Anzahl Zeilen geladen: {len(df)}")
        return df

    def save_to_csv(self, df: pd.DataFrame, file_path: str) -> None:
        path = Path(file_path).resolve()
        path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(path, sep=";", encoding="utf-8")
        print(f"Wetterdaten gespeichert unter: {path}")