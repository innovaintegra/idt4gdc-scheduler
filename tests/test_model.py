import unittest
from copy import deepcopy

from cpsat_scheduler.model import schedule_jobs


class TestCarbonCostScheduler(unittest.TestCase):
    def setUp(self):
        # Two simple test data centres
        self.data_centres = [
            {
                "forecasted_ci":    [50, 40, 30, 20, 10],
                "forecasted_price": [5, 4, 3, 2, 1],
                "available_cpus": 2,
                "available_gpus": 1,
            },
            {
                "forecasted_ci":    [20, 30, 40, 50, 60],
                "forecasted_price": [2, 3, 4, 5, 6],
                "available_cpus": 1,
                "available_gpus": 1,
            },
        ]

        # Two jobs: one CPU-heavy, one GPU-heavy
        self.jobs = [
            {
                "mode": "CPU",
                "int_cycles": 2,
                "float_cycles": 0,
                "priority": 1,
                "cost_weight": 1.0,
                "carbon_weight": 1.0,
            },
            {
                "mode": "GPU",
                "int_cycles": 0,
                "float_cycles": 2,
                "priority": 2,
                "cost_weight": 1.0,
                "carbon_weight": 1.0,
            },
        ]

        # Pre-compute aggregates used in ESO-01
        self.lowest_ci_dc_idx = min(
            range(len(self.data_centres)),
            key=lambda i: sum(self.data_centres[i]["forecasted_ci"])
        )
        self.lowest_cost_dc_idx = min(
            range(len(self.data_centres)),
            key=lambda i: sum(self.data_centres[i]["forecasted_price"])
        )
        self.lowest_ci_sum = sum(
            self.data_centres[self.lowest_ci_dc_idx]["forecasted_ci"]
        )
        self.lowest_cost_sum = sum(
            self.data_centres[self.lowest_cost_dc_idx]["forecasted_price"]
        )

    # --- Generic structural sanity checks ---
    def test_output_structure(self):
        """
        Base structural check:
        - Results is a non-empty list.
        - Each element is a 9-tuple:
          (dc_index, start_time, ci_slice, ci_sum, cost_slice,
           cost_sum, priority, job_type, pv_share)
        """
        results = schedule_jobs(self.data_centres, self.jobs)

        self.assertIsInstance(results, list)
        self.assertGreater(len(results), 0, "Scheduler returned an empty result list")

        for entry in results:
            with self.subTest(entry=entry):
                self.assertIsInstance(entry, tuple)
                self.assertEqual(
                    len(entry),
                    9,
                    f"Expected 9-element tuple, got {len(entry)}: {entry}",
                )

    def test_non_empty_input_produces_schedule(self):
        """Non-empty jobs + non-empty data centres should yield at least one scheduled job."""
        results = schedule_jobs(self.data_centres, self.jobs)
        self.assertIsNotNone(results)
        self.assertGreater(len(results), 0)

    # --- ESO-01: Optimisation with controlled forecasts and prices ---
    def test_eso_01_controlled_forecasts_and_prices(self):
        """
        ESO-01:
        With controlled CI and price curves, and symmetric weights, jobs should be
        allocated to the region which minimises total CI + cost across the window,
        and CI/cost in the resulting assignments should not exceed the baseline.
        """
        results = schedule_jobs(self.data_centres, self.jobs)

        # For this synthetic setup, DC 0 is best on both CI and price.
        best_dc_idx = min(
            range(len(self.data_centres)),
            key=lambda i: sum(self.data_centres[i]["forecasted_ci"])
                         + sum(self.data_centres[i]["forecasted_price"])
        )

        for (
            dc_idx,
            _start_time,
            _ci_slice,
            ci_sum,
            _cost_slice,
            cost_sum,
            _priority,
            _job_type,
            _pv_share,
        ) in results:
            with self.subTest(dc_idx=dc_idx, ci_sum=ci_sum, cost_sum=cost_sum):
                # All assignments should go to the best data centre
                self.assertEqual(
                    dc_idx,
                    best_dc_idx,
                    "Job not allocated to the lowest combined cost/CI region under controlled inputs.",
                )
                # CI and cost should not exceed the best-centre baselines
                self.assertLessEqual(
                    ci_sum,
                    self.lowest_ci_sum,
                    "Scheduled CI exceeds lowest CI baseline for controlled scenario.",
                )
                self.assertLessEqual(
                    cost_sum,
                    self.lowest_cost_sum,
                    "Scheduled cost exceeds lowest cost baseline for controlled scenario.",
                )

    # --- Cost / carbon weighting behaviour (still part of ESO-01 sanity) ---
    def test_cost_weight_impact(self):
        """
        Changing cost_weight should influence total scheduled cost:
        higher cost_weight should bias the optimiser towards cheaper patterns.
        """
        low_cost_jobs = deepcopy(self.jobs)
        for j in low_cost_jobs:
            j["cost_weight"] = 0.1
            j["carbon_weight"] = 1.0

        high_cost_jobs = deepcopy(self.jobs)
        for j in high_cost_jobs:
            j["cost_weight"] = 10.0
            j["carbon_weight"] = 1.0

        results_low_weight = schedule_jobs(self.data_centres, low_cost_jobs)
        results_high_weight = schedule_jobs(self.data_centres, high_cost_jobs)

        total_cost_low = sum(r[5] for r in results_low_weight)   # cost_sum index
        total_cost_high = sum(r[5] for r in results_high_weight)

        self.assertLessEqual(
            total_cost_high,
            total_cost_low,
            f"Total cost with high cost_weight ({total_cost_high}) "
            f"is higher than with low cost_weight ({total_cost_low}).",
        )

    # --- ESO-02: Resource-constraint compliance ---
    def test_eso_02_respects_resource_constraints_and_schedules_feasible_jobs(self):
        """
        ESO-02:
        - Configure a scenario where there are more jobs than an individual
          region's per-slot capacity would allow.
        - Check that per-(region, slot) CPU/GPU usage never exceeds capacity.
        - All jobs remain schedulable across the combined capacity, so the
          optimiser should return one schedule row per job.
        """
        data_centres = deepcopy(self.data_centres)
        # Tighten capacities so it's easy to exceed per-slot capacity in the "best" DC
        data_centres[0]["available_cpus"] = 1
        data_centres[0]["available_gpus"] = 0
        data_centres[1]["available_cpus"] = 1
        data_centres[1]["available_gpus"] = 0

        # Three CPU-only jobs; more than any single (dc, slot) can host
        jobs = [
            {
                "mode": "CPU",
                "int_cycles": 1,
                "float_cycles": 0,
                "priority": i,
                "cost_weight": 1.0,
                "carbon_weight": 1.0,
            }
            for i in range(3)
        ]

        results = schedule_jobs(data_centres, jobs)

        # All three CPU jobs should be scheduled somewhere
        self.assertEqual(
            len(results),
            len(jobs),
            "Not all feasible jobs were scheduled under available capacity.",
        )

        # Per-(dc, slot) capacity usage must not be exceeded
        cap_usage = {}
        for dc_idx, start_time, *_rest, job_type, _pv_share in results:
            key = (dc_idx, start_time)
            cap_usage.setdefault(key, {"CPU": 0, "GPU": 0})
            cap_usage[key][job_type] += 1

        for (dc_idx, slot), usage in cap_usage.items():
            with self.subTest(dc_idx=dc_idx, slot=slot, usage=usage):
                dc = data_centres[dc_idx]
                self.assertLessEqual(
                    usage["CPU"],
                    dc["available_cpus"],
                    f"CPU capacity exceeded at dc {dc_idx}, slot {slot}",
                )
                self.assertLessEqual(
                    usage["GPU"],
                    dc["available_gpus"],
                    f"GPU capacity exceeded at dc {dc_idx}, slot {slot}",
                )

    # --- ESO-03: Scheduled ingestion & optimisation trigger behaviour (unit-level) ---
    def test_eso_03_uses_latest_forecasts_and_prices_each_run(self):
        """
        ESO-03 (part 1, at unit level):
        Calling schedule_jobs with updated forecast/price data should change the
        allocation pattern, demonstrating that each run consumes the latest inputs.
        """
        # First run with original forecasts/prices
        results_v1 = schedule_jobs(self.data_centres, self.jobs)
        assigned_dcs_v1 = {r[0] for r in results_v1}

        # Second run with deliberately inverted quality:
        # make DC0 much worse and DC1 much better
        updated_dcs = deepcopy(self.data_centres)
        updated_dcs[0]["forecasted_ci"] = [100] * 5
        updated_dcs[0]["forecasted_price"] = [100] * 5
        updated_dcs[1]["forecasted_ci"] = [1] * 5
        updated_dcs[1]["forecasted_price"] = [1] * 5

        results_v2 = schedule_jobs(updated_dcs, self.jobs)
        assigned_dcs_v2 = {r[0] for r in results_v2}

        # If the optimiser is consuming the new data, the chosen regions should change
        self.assertNotEqual(
            assigned_dcs_v1,
            assigned_dcs_v2,
            "Assignments did not change after forecasts/prices were radically updated.",
        )

    def test_eso_03_infeasible_jobs_remain_unscheduled(self):
        """
        ESO-03 (part 2, at unit level):
        Jobs that are infeasible given current capacities (e.g. GPU jobs when no
        GPUs are available) should not appear in the schedule, reflecting that they
        'remain in the queue' / unscheduled.
        """
        no_gpu_dcs = deepcopy(self.data_centres)
        for dc in no_gpu_dcs:
            dc["available_gpus"] = 0

        gpu_only_jobs = [
            {
                "mode": "GPU",
                "int_cycles": 0,
                "float_cycles": 2,
                "priority": 1,
                "cost_weight": 1.0,
                "carbon_weight": 1.0,
            }
        ]

        results = schedule_jobs(no_gpu_dcs, gpu_only_jobs)

        # No GPU job can be feasibly scheduled; result should be empty
        self.assertTrue(
            (results is None) or (len(results) == 0),
            "Infeasible GPU jobs were scheduled despite zero GPU capacity.",
        )


if __name__ == "__main__":
    unittest.main()
