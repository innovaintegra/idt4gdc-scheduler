# Carbon- and Cost-Aware Compute Job Scheduling

This project schedules compute jobs across data centres so that they run where and when electricity is
cleanest and cheapest. The scheduling problem is modelled as a constraint program and solved with the
CP-SAT solver from [Google OR-Tools](https://developers.google.com/optimization). For a horizon of
half-hour slots, the model chooses a data centre and a start slot for every job:

- **Objective:** minimise each job's weighted carbon intensity and electricity price over its run, with
  higher-priority jobs pulled earlier.
- **Constraints:** every job runs once, for its full duration, within the horizon; the CPU and GPU nodes
  in use at each site never exceed what is available in any slot.

It was developed in the iDT4GDC project, where it plans workload across data centre digital twins using
regional carbon intensity forecasts from NESO and Octopus Agile electricity prices.

## Project structure

```
cpsat_scheduler/
|-- model.py              # Planning model: time windows, fixed jobs, reserved capacity, on-site PV, batteries
|-- rolling_model.py      # Rolling re-planning model used in the scheduler evaluation
`-- data/
    |-- carbon_intensity.py   # Regional carbon intensity forecasts (NESO Carbon Intensity API)
    `-- energy_prices.py      # Half-hourly Octopus Agile prices
examples/demo.ipynb       # Fetches live forecasts, schedules jobs and plots the plan
tests/                    # Unit tests for both models, plus optional live API checks
pyproject.toml            # Package definition and dependencies
LICENSE                   # GNU Affero General Public License v3.0
```

## Installation

```bash
git clone https://github.com/innovaintegra/idt4gdc-scheduler.git
cd idt4gdc-scheduler
pip install .
```

This installs the `cpsat_scheduler` package and its dependencies (OR-Tools, requests, pandas). Use
`pip install -e .` instead to work on the code, and `pip install ".[examples]"` to also install what the
example notebook needs (Matplotlib, Jupyter). Requires Python 3.9 or later.

## Quick start

```python
from cpsat_scheduler.model import schedule_jobs

data_centres = [
    {
        "forecasted_ci": [210, 180, 120, 90],     # gCO2/kWh per half-hour slot
        "forecasted_price": [28, 25, 19, 22],     # p/kWh per slot
        "available_cpus": 64,
        "available_gpus": 8
    },
    {
        "forecasted_ci": [150, 140, 160, 170],
        "forecasted_price": [30, 31, 29, 27],
        "available_cpus": 32,
        "available_gpus": 4
    }
]
jobs = [
    {
        "mode": "CPU",
        "int_cycles": 2,           # slots
        "resource_count": 16,      # nodes
        "priority": 0,
        "carbon_weight": 1,
        "cost_weight": 1
    },
    {
        "mode": "GPU",
        "float_cycles": 1,
        "resource_count": 4,
        "priority": 1,
        "carbon_weight": 1,
        "cost_weight": 0
    }
]

plan = schedule_jobs(data_centres, jobs)   # one entry per job, in order; None if infeasible
for dc, start, ci, ci_sum, price, price_sum, priority, mode, pv_share in plan:
    print(f"{mode} job at data centre {dc}, slot {start}: "
          f"mean {ci_sum / len(ci):.0f} gCO2/kWh, {price_sum / len(price):.1f} p/kWh")
```

See `examples/demo.ipynb` for a complete example with live forecasts.

## Planning model (`cpsat_scheduler/model.py`)

`schedule_jobs(data_centres, jobs)` plans every job and returns, per job in input order,
`(data_centre, start_slot, ci_slice, ci_sum, price_slice, price_sum, priority, mode, pv_share)`: the
carbon intensity and price over the job's slots (less any share covered by on-site PV), and that share
(0-1). It returns `None` if no feasible plan exists.

**Data centres** (all forecasts have one value per slot; the model needs whole numbers):

| Field | Meaning |
|---|---|
| `forecasted_ci` | Carbon intensity per slot (e.g. gCO2/kWh) |
| `forecasted_price` | Electricity price per slot (e.g. p/kWh, may be negative) |
| `available_cpus`, `available_gpus` | CPU and GPU nodes available |
| `reserved_cpus`, `reserved_gpus` | Optional: nodes already busy per slot |
| `pv_surplus_w`, `pue_job` | Optional: on-site PV surplus per slot (W) and the PUE applied to job power |
| `battery`, `base_load_kw` | Optional: an on-site battery (below) and the site's base load per slot (kW) |

**Jobs:**

| Field | Meaning |
|---|---|
| `mode` | `"CPU"` or `"GPU"` |
| `int_cycles` / `float_cycles` | Duration in slots on CPU / GPU nodes (the one matching `mode` is used) |
| `resource_count` | Nodes used (default 1) |
| `carbon_weight`, `cost_weight` | Weights of carbon and price in the objective (fractional allowed, 2 decimals) |
| `priority` | Pulls the job earlier (0 = no preference for an early start) |
| `window_start`, `window_end` | Optional: earliest and latest start slot (inclusive; see below) |
| `data_centre`, `start_time` | Optional: fix the job's site and start slot (already confirmed jobs) |
| `it_w` | Optional: IT power at full load (W), needed for on-site PV and batteries |

**Start windows** are hard constraints: the job starts in a slot from `window_start` to `window_end`,
and must still finish within the horizon. If any job's window can't be met (for example it begins after
the last slot from which the job could finish, or `window_end` is before `window_start`), there is no
feasible plan and `schedule_jobs` returns `None`, so check windows before calling it.

**On-site PV and batteries.** PV surplus can cover all or part of a job's power while it runs; covered
power is charged no grid carbon or price. A `battery` is a dict with `power_kw`, `capacity_kwh`,
`efficiency` (0-1), `soc_kwh` (state of charge at the start), `grid_charging` (bool), `carbon_weight`
and `cost_weight`. The model plans its charging (from PV surplus and, if allowed, the grid) and
discharging alongside the jobs, never ending the horizon below its starting charge, and writes the plan
back to the data centre as `battery_plan` (`charge_pv_kw`, `charge_grid_kw`, `discharge_kw`, `soc_kwh`).

**Solver settings** (environment variables): `SOLVER_TIME_LIMIT_S` (default 30; the best plan found by
then is returned), `SOLVER_WORKERS` (default 8) and `SOLVER_RELATIVE_GAP` (default 0.001).

## Rolling model (`cpsat_scheduler/rolling_model.py`)

The variant used to evaluate schedulers by rolling re-planning, where the plan is recomputed as jobs
arrive and earlier jobs keep their nodes. `schedule_jobs(data_centres, jobs, reserved_cpu=None,
reserved_gpu=None)` differs from the planning model in that:

- busy nodes are given as `reserved_cpu` / `reserved_gpu` arrays (data centre x slot);
- a job that can't be placed is left unscheduled (a penalty in the objective larger than the cost of
  running any job, so a job that fits is never left out) and reported as
  `(-1, -1, [], 0, [], 0, priority, "UNSCHEDULED")`; other entries are 8-tuples without `pv_share`;
- jobs use `cpu_nodes` / `gpu_nodes` (default 1) and optional `earliest_start` / `latest_start`, which
  are clamped to the slots from which the job can finish (an impossible window doesn't block the plan);
- all data centres must have the same horizon;
- `set_cp_seed(seed)` makes solves repeatable (one search worker and a fixed seed);
- `set_cp_time_limit(seconds)` limits each solve, which then returns the best plan found by then
  (no limit by default).

There is no PV or battery support in this model.

## Tests

```bash
python -m unittest discover -s tests -t .
```

The live API checks (`tests/test_live_feeds.py`) call the NESO and Octopus APIs and only run with
`RUN_LIVE_TESTS=1` set.

## Data sources

- Carbon intensity forecasts: NESO Carbon Intensity API (<https://carbonintensity.org.uk/>).
- Electricity prices: Octopus Energy's public API (Agile tariff).

Both are public APIs that need no key; use them in line with their providers' terms.

## Licence

Copyright (C) 2025-2026 Innova Integra

This program is free software: you can redistribute it and/or modify it under the terms of the GNU Affero
General Public License as published by the Free Software Foundation, version 3 (AGPL-3.0).

This program is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even
the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU Affero General
Public License for more details.

The full text is in [LICENSE](LICENSE). Under this licence, anyone who runs a modified version as a network
service must offer its users the modified source code.
