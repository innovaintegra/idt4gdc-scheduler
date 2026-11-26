"""Tests for the planning model's time windows, fixed jobs, reserved capacity, on-site PV and batteries."""
import unittest

from cpsat_scheduler.model import schedule_jobs


def dc(ci, price, cpus=1, gpus=0, **extra):
    return {"forecasted_ci": list(ci), "forecasted_price": list(price),
            "available_cpus": cpus, "available_gpus": gpus, **extra}


def job(slots=1, priority=0, carbon_weight=1, cost_weight=0, **extra):
    return {"mode": "CPU", "int_cycles": slots, "float_cycles": 0, "priority": priority,
            "carbon_weight": carbon_weight, "cost_weight": cost_weight, **extra}


class TestPlanningModelFeatures(unittest.TestCase):
    def test_runs_in_the_lowest_carbon_slots(self):
        result = schedule_jobs([dc([90, 80, 10, 20, 70], [0] * 5)], [job(slots=2)])
        self.assertEqual(result[0][1], 2)            # slots 2-3: 10 + 20
        self.assertEqual(result[0][3], 30)

    def test_time_window_limits_the_start(self):
        # Cheapest start is slot 2, but the window only allows starts 0-1
        result = schedule_jobs([dc([90, 80, 10, 20, 70], [0] * 5)], [job(slots=2, window_end=1)])
        self.assertIn(result[0][1], (0, 1))
        result = schedule_jobs([dc([10, 20, 90, 90, 90], [0] * 5)], [job(slots=2, window_start=3)])
        self.assertEqual(result[0][1], 3)

    def test_start_window_with_both_ends(self):
        # The lowest-carbon start is slot 0; the window allows only starts 2-3, so the better of those
        result = schedule_jobs([dc([10, 90, 60, 30, 20, 90], [0] * 6)], [job(slots=2, window_start=2, window_end=3)])
        self.assertEqual(result[0][1], 3)

    def test_impossible_window_gives_no_plan(self):
        centres = [dc([10, 20, 30, 40], [0] * 4)]
        self.assertIsNone(schedule_jobs(centres, [job(slots=2, window_start=3)]))       # can't finish in time
        self.assertIsNone(schedule_jobs(centres, [job(window_start=2, window_end=1)]))  # inverted

    def test_fixed_job_keeps_its_slot(self):
        result = schedule_jobs([dc([90, 10, 10, 10], [0] * 4)], [job(data_centre=0, start_time=0)])
        self.assertEqual((result[0][0], result[0][1]), (0, 0))

    def test_reserved_capacity_is_respected(self):
        # The only CPU is busy in the low-carbon slots 0-1, so the job must run later
        centre = dc([10, 10, 50, 60], [0] * 4, cpus=1, reserved_cpus=[1, 1, 0, 0])
        result = schedule_jobs([centre], [job()])
        self.assertEqual(result[0][1], 2)

    def test_priority_pulls_a_job_earlier(self):
        centres = [dc([20, 20, 19, 19], [0] * 4)]
        self.assertEqual(schedule_jobs(centres, [job(priority=0)])[0][1], 2)
        self.assertEqual(schedule_jobs(centres, [job(priority=5)])[0][1], 0)

    def test_negative_prices_are_allowed(self):
        result = schedule_jobs([dc([0] * 4, [5, -3, 4, 6])], [job(carbon_weight=0, cost_weight=1)])
        self.assertEqual(result[0][1], 1)
        self.assertEqual(result[0][5], -3)

    def test_pv_surplus_covers_a_job(self):
        # 1 kW of surplus in slot 2 covers a 1 kW job there entirely, so it beats the lower-carbon slot 0
        centre = dc([40, 90, 60, 90], [0] * 4, pv_surplus_w=[0, 0, 1000, 0])
        result = schedule_jobs([centre], [job(it_w=1000)])
        self.assertEqual(result[0][1], 2)
        self.assertAlmostEqual(result[0][8], 1.0)    # pv_share
        self.assertEqual(result[0][3], 0)            # no grid carbon charged

    def test_battery_shifts_energy_to_low_carbon_slots(self):
        battery = {"power_kw": 1, "capacity_kwh": 1, "efficiency": 1.0, "soc_kwh": 0,
                   "grid_charging": True, "carbon_weight": 1, "cost_weight": 0}
        centre = dc([10, 10, 300, 300], [0] * 4, battery=battery, base_load_kw=[5, 5, 5, 5])
        result = schedule_jobs([centre], [job(it_w=1000)])
        self.assertIsNotNone(result)
        plan = centre["battery_plan"]
        self.assertGreater(sum(plan["charge_grid_kw"][:2]), 0)      # charges when carbon is low
        self.assertGreater(sum(plan["discharge_kw"][2:]), 0)        # discharges when it is high
        self.assertGreaterEqual(plan["soc_kwh"][-1], plan["soc_kwh"][0])
        self.assertEqual(len(plan["soc_kwh"]), 5)                   # each slot's start, plus the end


if __name__ == "__main__":
    unittest.main()
