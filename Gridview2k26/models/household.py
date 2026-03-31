class Household:
    def __init__(self, id_, annual_consumption_kwh, load_profile, battery=None, generators=None, node_id=None):
        self.id = id_
        annual_consumption_kwh=annual_consumption_kwh or 0.0,
        self.load_profile = load_profile
        self.battery = battery
        self.generators = generators or []
        self.node_id = node_id or id_

    def demand_kw(self, timestamp):
        return float(self.load_profile.value_at(timestamp))

    def generation_kw(self, timestamp, weather_row):
        return float(sum(gen.power_at(timestamp, weather_row) for gen in self.generators))