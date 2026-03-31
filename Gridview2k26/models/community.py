from __future__ import annotations

from collections import defaultdict
import heapq
import math


class Community:
    def __init__(self, households=None, lines=None):
        self.households = households or []
        self.lines = lines or []
        self.node_map = defaultdict(list)
        for hh in self.households:
            self.node_map[hh.node_id].append(hh)

    def add_household(self, household):
        self.households.append(household)
        self.node_map[household.node_id].append(household)

    def add_line(self, line):
        self.lines.append(line)

    def exchange_power(self, row_result, dt_hours):
        surplus = {}
        deficit = {}
        result = {'total_losses_kw': 0.0, 'num_flows': 0}

        for hh in self.households:
            net = float(row_result.get(f"{hh.id}_net_kw", 0.0))
            row_result[f"{hh.id}_import_kw"] = 0.0
            row_result[f"{hh.id}_export_kw"] = 0.0
            row_result[f"{hh.id}_unserved_kw"] = 0.0

            if net > 0:
                surplus[hh.id] = net
            elif net < 0:
                deficit[hh.id] = -net

        for def_id, remaining_deficit in deficit.items():
            def_hh = self._get_household(def_id)
            candidates = []

            for sur_id, available_surplus in surplus.items():
                if available_surplus <= 0:
                    continue
                sur_hh = self._get_household(sur_id)
                path = self._find_best_path(sur_hh.node_id, def_hh.node_id)
                if path is None:
                    continue
                candidates.append((path['loss_factor'], sur_id, available_surplus, path))

            candidates.sort(key=lambda item: item[0])

            for _, sur_id, _, path in candidates:
                if remaining_deficit <= 1e-9:
                    break

                available_surplus = surplus[sur_id]
                if available_surplus <= 1e-9:
                    continue

                combined_loss = path['loss_factor']
                delivered_fraction = max(0.0, 1.0 - combined_loss)
                if delivered_fraction <= 1e-9:
                    continue

                path_capacity = path['capacity_kw']
                max_sendable = min(available_surplus, path_capacity)
                required_from_source = remaining_deficit / delivered_fraction
                transfer_kw = min(max_sendable, required_from_source)
                delivered_kw = transfer_kw * delivered_fraction
                loss_kw = transfer_kw - delivered_kw

                surplus[sur_id] -= transfer_kw
                remaining_deficit -= delivered_kw
                result['total_losses_kw'] += loss_kw
                result['num_flows'] += 1

                row_result[f"{sur_id}_export_kw"] += transfer_kw
                row_result[f"{def_id}_import_kw"] += delivered_kw

            row_result[f"{def_id}_unserved_kw"] = max(0.0, remaining_deficit)

        for sur_id, remaining_surplus in surplus.items():
            row_result[f"{sur_id}_export_kw"] += max(0.0, remaining_surplus)

        return result

    def _get_household(self, household_id):
        for hh in self.households:
            if hh.id == household_id:
                return hh
        raise KeyError(f'Haushalt nicht gefunden: {household_id}')

    def _build_graph(self):
        graph = defaultdict(list)
        for line in self.lines:
            graph[line.from_node].append((line.to_node, line))
            graph[line.to_node].append((line.from_node, line))
        return graph

    def _find_best_path(self, from_node, to_node):
        if from_node == to_node:
            return {'loss_factor': 0.0, 'capacity_kw': math.inf, 'path': [from_node]}

        graph = self._build_graph()
        queue = [(0.0, math.inf, from_node, [from_node])]
        best_cost = {from_node: 0.0}

        while queue:
            cost, capacity, node, path = heapq.heappop(queue)
            if node == to_node:
                return {
                    'loss_factor': 1.0 - math.exp(-cost),
                    'capacity_kw': capacity,
                    'path': path,
                }

            if cost > best_cost.get(node, math.inf):
                continue

            for neighbor, line in graph.get(node, []):
                if line.loss_factor >= 1.0:
                    continue
                edge_cost = -math.log(max(1e-9, 1.0 - line.loss_factor))
                next_cost = cost + edge_cost
                if next_cost + 1e-12 < best_cost.get(neighbor, math.inf):
                    best_cost[neighbor] = next_cost
                    next_capacity = min(capacity, float(line.max_power_kw))
                    heapq.heappush(queue, (next_cost, next_capacity, neighbor, path + [neighbor]))

        return None

    @classmethod
    def from_scenario(cls, scenario_dict, profile_manager=None):
        from models.household import Household
        from models.battery import Battery
        from models.generator import PVGenerator, WindGenerator
        from models.line import Line

        households = []
        lines = []

        for hh_data in scenario_dict.get('households', []):
            battery = Battery(**hh_data['battery']) if 'battery' in hh_data else None

            load_profile = None
            annual_consumption_kwh = hh_data.get('annual_consumption_kwh')

            if profile_manager:
                weekday_profile = hh_data.get('weekday_profile', hh_data.get('workday_profile', 1))
                weekend_profile = hh_data.get('weekend_profile', weekday_profile)

                load_profile = profile_manager.get_profile(
                weekday_profile=weekday_profile,
                weekend_profile=weekend_profile,
                )

                if annual_consumption_kwh is None:
                    annual_consumption_kwh = round(load_profile.annual_consumption_kwh_estimate, 2)

            generators = []
            for gen_data in hh_data.get('generators', []):
                gen_type = gen_data.get('type', '').upper()
                cfg = {k: v for k, v in gen_data.items() if k != 'type'}
                if gen_type == 'PV':
                    generators.append(PVGenerator(**cfg))
                elif gen_type == 'WIND':
                    generators.append(WindGenerator(**cfg))
                else:
                    raise ValueError(f'Unbekannter Generatortyp: {gen_type}')

            hh = Household(
                id_=hh_data['id'],
                annual_consumption_kwh=hh_data.get('annual_consumption_kwh', 3000),
                load_profile=load_profile,
                battery=battery,
                generators=generators,
                node_id=hh_data.get('node_id', hh_data['id']),
            )
            households.append(hh)

        for line_data in scenario_dict.get('lines', []):
            lines.append(Line(**line_data))

        return cls(households=households, lines=lines)