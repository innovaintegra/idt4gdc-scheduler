"""Tests for the rolling re-planning model."""
import unittest

from cpsat_scheduler.rolling_model import schedule_jobs, set_cp_seed, set_cp_time_limit


def dc(ci, price, cpus=1, gpus=0):
    return {"forecasted_ci": list(ci), "forecasted_price": list(price),
            "available_cpus": cpus, "available_gpus": gpus}


def job(slots=1, mode="CPU", priority=0, carbon_weight=1.0, cost_weight=0.0, **extra):
    return {"mode": mode, "int_cycles": slots if mode == "CPU" else 0,
            "float_cycles": slots if mode == "GPU" else 0, "priority": priority,
            "carbon_weight": carbon_weight, "cost_weight": cost_weight, **extra}


class TestRollingModel(unittest.TestCase):
    def tearDown(self):
        set_cp_seed(None)
        set_cp_time_limit(None)

    def test_result_structure(self):
        result = schedule_jobs([dc([30, 10, 20], [1, 1, 1])], [job()])
        self.assertEqual(len(result), 1)
        dc_idx, start, ci_slice, ci_sum, cost_slice, cost_sum, priority, mode = result[0]
        self.assertEqual((dc_idx, start, ci_slice, ci_sum, mode), (0, 1, [10], 10, "CPU"))

    def test_picks_the_lower_carbon_data_centre(self):
        centres = [dc([50, 50, 50], [0] * 3), dc([5, 5, 5], [0] * 3)]
        self.assertEqual(schedule_jobs(centres, [job(slots=2)])[0][0], 1)

    def test_reserved_capacity_moves_the_job(self):
        centres = [dc([10, 10, 50, 60], [0] * 4)]
        result = schedule_jobs(centres, [job()], reserved_cpu=[[1, 1, 0, 0]])
        self.assertEqual(result[0][1], 2)

    def test_start_limits(self):
        result = schedule_jobs([dc([90, 10, 10, 90], [0] * 4)], [job(earliest_start=2, latest_start=3)])
        self.assertEqual(result[0][1], 2)

    def test_impossible_start_limits_are_clamped(self):
        centres = [dc([50, 40, 30, 20], [0] * 4)]
        self.assertEqual(schedule_jobs(centres, [job(slots=2, earliest_start=5)])[0][1], 2)  # last possible start

    def test_job_without_capacity_stays_unscheduled(self):
        result = schedule_jobs([dc([10, 10], [0, 0], cpus=1, gpus=0)], [job(mode="GPU")])
        self.assertEqual(result[0][-1], "UNSCHEDULED")

    def test_costly_job_that_fits_is_not_left_out(self):
        # 6 slots at 300 g/kWh with weight 1 cost 1,800,000 in the objective: more than a skip penalty
        # of 1,000,000, under which this job was left unscheduled although it fits
        result = schedule_jobs([dc([300] * 6, [0] * 6)], [job(slots=6)])
        self.assertEqual(result[0][:2], (0, 0))

    def test_time_limit_still_returns_a_plan(self):
        set_cp_time_limit(5)
        centres = [dc([50, 50, 50], [0] * 3), dc([5, 5, 5], [0] * 3)]
        self.assertEqual(schedule_jobs(centres, [job(slots=2)])[0][0], 1)

    def test_horizons_must_match(self):
        with self.assertRaises(ValueError):
            schedule_jobs([dc([1, 2], [1, 2]), dc([1, 2, 3], [1, 2, 3])], [job()])

    def test_seeded_solves_repeat(self):
        set_cp_seed(7)
        centres = [dc([10, 10, 10, 10], [0] * 4, cpus=2), dc([10, 10, 10, 10], [0] * 4, cpus=2)]
        jobs = [job(slots=2) for _ in range(4)]
        first = schedule_jobs(centres, jobs)
        self.assertEqual(first, schedule_jobs(centres, jobs))


if __name__ == "__main__":
    unittest.main()
