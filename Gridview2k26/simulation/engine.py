# simulation/engine.py
import pandas as pd

class SimulationEngine:
    def __init__(self, community, weather_df, timestep_minutes=10):
        self.community = community
        self.weather_df = weather_df
        self.dt_hours = timestep_minutes / 60

    def run(self):
        records = []

        for ts, weather_row in self.weather_df.iterrows():
            row_result = {"timestamp": ts}

            for hh in self.community.households:
                demand_kw = hh.demand_kw(ts)
                generation_kw = hh.generation_kw(ts, weather_row)
                net_kw = generation_kw - demand_kw

                row_result[f"{hh.id}_demand_kw"] = demand_kw
                row_result[f"{hh.id}_generation_kw"] = generation_kw
                row_result[f"{hh.id}_net_before_battery_kw"] = net_kw

                if hh.battery is not None:
                    battery_result = hh.battery.apply_power_balance(net_kw, self.dt_hours)
                    net_kw = battery_result["net_kw"]

                    row_result[f"{hh.id}_battery_charge_kw"] = battery_result["battery_charge_kw"]
                    row_result[f"{hh.id}_battery_discharge_kw"] = battery_result["battery_discharge_kw"]
                    row_result[f"{hh.id}_soc_kwh"] = battery_result["soc_kwh"]
                else:
                    row_result[f"{hh.id}_battery_charge_kw"] = 0.0
                    row_result[f"{hh.id}_battery_discharge_kw"] = 0.0
                    row_result[f"{hh.id}_soc_kwh"] = None

                row_result[f"{hh.id}_net_kw"] = net_kw

            network_result = self.community.exchange_power(row_result, self.dt_hours)
            row_result.update(network_result)

            records.append(row_result)

        return pd.DataFrame(records)