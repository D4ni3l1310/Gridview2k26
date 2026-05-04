# models/battery.py

class Battery:
    def __init__(
        self,
        capacity_kwh,
        soc_kwh,
        max_charge_kw,
        max_discharge_kw,
        efficiency_charge=0.9797,
        efficiency_discharge=0.96,
    ):
        self.capacity_kwh = capacity_kwh
        self.soc_kwh = soc_kwh
        self.max_charge_kw = max_charge_kw
        self.max_discharge_kw = max_discharge_kw
        self.efficiency_charge = efficiency_charge
        self.efficiency_discharge = efficiency_discharge

    def apply_power_balance(self, net_kw, dt_hours):
        """
        net_kw > 0  -> Überschuss, Batterie kann laden
        net_kw < 0  -> Defizit, Batterie kann entladen

        Rückgabe:
        {
            "net_kw": Restleistung nach Batterie,
            "battery_charge_kw": elektrische Ladeleistung in die Batterie,
            "battery_discharge_kw": elektrische Entladeleistung aus der Batterie,
            "soc_kwh": neuer Ladezustand
        }
        """

        result = {
            "net_kw": net_kw,
            "battery_charge_kw": 0.0,
            "battery_discharge_kw": 0.0,
            "soc_kwh": self.soc_kwh,
        }

        if dt_hours <= 0:
            return result

        # ----------------------------
        # Laden bei Überschuss
        # ----------------------------
        if net_kw > 0:
            available_surplus_kw = net_kw
            available_capacity_kwh = max(0.0, self.capacity_kwh - self.soc_kwh)

            # Wie viel elektrische Leistung darf maximal in die Batterie fließen,
            # ohne die Kapazität zu überschreiten?
            if self.efficiency_charge > 0:
                capacity_limited_charge_kw = available_capacity_kwh / (dt_hours * self.efficiency_charge)
            else:
                capacity_limited_charge_kw = 0.0

            actual_charge_kw = min(
                available_surplus_kw,
                self.max_charge_kw,
                capacity_limited_charge_kw,
            )

            # Gespeicherte Energie ist kleiner wegen Ladeverlusten
            stored_energy_kwh = actual_charge_kw * dt_hours * self.efficiency_charge
            self.soc_kwh += stored_energy_kwh

            # volle elektrische Ladeleistung verschwindet aus dem Überschuss
            result["battery_charge_kw"] = actual_charge_kw
            result["net_kw"] = net_kw - actual_charge_kw
            result["soc_kwh"] = self.soc_kwh
            return result

        # ----------------------------
        # Entladen bei Defizit
        # ----------------------------
        if net_kw < 0:
            deficit_kw = -net_kw

            # Maximal an die Last abgebbare Leistung aus aktuellem SoC
            max_deliverable_kw_from_soc = (self.soc_kwh * self.efficiency_discharge) / dt_hours

            actual_discharge_kw = min(
                deficit_kw,
                self.max_discharge_kw,
                max_deliverable_kw_from_soc,
            )

            # Aus dem Speicher muss wegen Entladeverlusten mehr Energie entnommen werden
            if self.efficiency_discharge > 0:
                removed_energy_kwh = (actual_discharge_kw * dt_hours) / self.efficiency_discharge
            else:
                removed_energy_kwh = 0.0

            self.soc_kwh -= removed_energy_kwh

            result["battery_discharge_kw"] = actual_discharge_kw
            result["net_kw"] = net_kw + actual_discharge_kw
            result["soc_kwh"] = self.soc_kwh
            return result

        return result