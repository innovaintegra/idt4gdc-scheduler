"""Planning model: schedule jobs across data centres over a horizon of half-hour slots.

Each job is given a data centre and a start slot so that the total of its weighted carbon intensity and
electricity price over its run is as low as possible, with higher-priority jobs pulled earlier. Jobs may
be limited to a start window or fixed in place, data centres may have nodes already reserved, and
on-site PV surplus and batteries can be planned alongside the jobs. See the README for the input fields.
"""
import os
import sys

from ._common import cast_to_int, cp_model, estimate_duration  # noqa: F401  (cast_to_int re-exported)

# CP-SAT needs integer coefficients. Carbon and cost weights may be fractional (e.g. 0.1), so they are
# multiplied by WEIGHT_SCALE and kept to 2 decimal places; the priority term is scaled to match.
WEIGHT_SCALE = 100
# PV shares are percentages, so every carbon and cost term is scaled by PCT to keep them integers.
PCT = 100


def _weight(value) -> int:
    return round(float(value) * WEIGHT_SCALE)


def schedule_jobs(data_centres, jobs):
    """Plan every job: returns, per job in input order, a tuple
    `(data_centre, start_slot, ci_slice, ci_sum, price_slice, price_sum, priority, mode, pv_share)`,
    or None if no feasible plan exists (or none is found within the time limit).

    `ci_slice` and `price_slice` are the carbon intensity and price over the job's slots, less the share
    covered by on-site PV; `pv_share` is that share (0-1). Battery plans are written back to their data
    centres as `battery_plan`.
    """
    for dc in data_centres:
        if len(dc["forecasted_price"]) != len(dc["forecasted_ci"]):
            raise ValueError("forecasted_ci and forecasted_price must have the same length")

    model = cp_model.CpModel()
    num_dcs, num_jobs = len(data_centres), len(jobs)
    horizon = [len(dc["forecasted_ci"]) for dc in data_centres]   # slots per data centre
    duration = [estimate_duration(job) for job in jobs]

    def start_slots(d, s):
        """Slots in which job s can start at data centre d and still finish within the horizon."""
        return range(horizon[d] - duration[s] + 1)

    # x[d][s][i]: job s starts at data centre d in slot i
    x = [[[model.NewBoolVar(f"x_{d}_{s}_{i}") for i in start_slots(d, s)] for s in range(num_jobs)]
         for d in range(num_dcs)]
    start_time = [model.NewIntVar(0, max(horizon) - 1, f"start_time_{s}") for s in range(num_jobs)]

    # Each job starts exactly once, within its window if it has one
    for s, job in enumerate(jobs):
        if "data_centre" in job and "start_time" in job:      # already confirmed: fixed in place
            model.Add(x[job["data_centre"]][s][job["start_time"]] == 1)
            model.Add(start_time[s] == job["start_time"])

        model.Add(sum(x[d][s][i] for d in range(num_dcs) for i in start_slots(d, s)) == 1)
        for d in range(num_dcs):
            for i in start_slots(d, s):
                model.Add(start_time[s] == i).OnlyEnforceIf(x[d][s][i])

        if "window_start" in job:
            for d in range(num_dcs):
                for i in range(min(max(0, job["window_start"]), len(start_slots(d, s)))):
                    model.Add(x[d][s][i] == 0)
        if "window_end" in job:
            for d in range(num_dcs):
                for i in range(job["window_end"] + 1, len(start_slots(d, s))):
                    model.Add(x[d][s][i] == 0)

    # Capacity: in every slot, the nodes used by running jobs fit within each data centre's available
    # nodes, less any `reserved_cpus` / `reserved_gpus` (nodes already busy). Fixed jobs are always
    # allowed: should they and the reserved nodes exceed a slot's capacity, it is raised to what they
    # need rather than making the whole plan infeasible.
    pinned = [{"CPU": [0] * horizon[d], "GPU": [0] * horizon[d]} for d in range(num_dcs)]
    for s, job in enumerate(jobs):
        if "data_centre" in job and "start_time" in job:
            load = pinned[job["data_centre"]][job["mode"]]
            for t in range(job["start_time"], min(job["start_time"] + duration[s], len(load))):
                load[t] += job.get("resource_count", 1)

    for d, dc in enumerate(data_centres):
        reserved_cpus = dc.get("reserved_cpus") or [0] * horizon[d]
        reserved_gpus = dc.get("reserved_gpus") or [0] * horizon[d]
        for t in range(horizon[d]):
            cpus = max(dc["available_cpus"] - (reserved_cpus[t] if t < len(reserved_cpus) else 0), pinned[d]["CPU"][t])
            gpus = max(dc["available_gpus"] - (reserved_gpus[t] if t < len(reserved_gpus) else 0), pinned[d]["GPU"][t])
            cpu_use, gpu_use = [], []
            for s, job in enumerate(jobs):
                nodes = job.get("resource_count", 1)
                # starts from which job s is still running in slot t
                for i in range(max(0, t - duration[s] + 1), min(t + 1, len(start_slots(d, s)))):
                    (cpu_use if job["mode"] == "CPU" else gpu_use).append(nodes * x[d][s][i])
            if cpu_use:
                model.Add(sum(cpu_use) <= cpus)
            if gpu_use:
                model.Add(sum(gpu_use) <= gpus)

    # On-site PV (optional per data centre: `pv_surplus_w`, W per slot above the site's base load, and
    # `pue_job`; jobs need `it_w`, their IT power at full load). pv[s][(d, t)] is the percentage of job
    # s's power in slot t at data centre d covered by the surplus. It can only be non-zero while the job
    # runs there, and the covered power (plus any battery charging from PV) fits within the slot's
    # surplus. Covered power is charged no grid carbon or price. Without any surplus there are no such
    # variables, and the plan is the same as without PV.
    pv = [{} for _ in range(num_jobs)]
    charge_pv = [{} for _ in range(num_dcs)]   # battery charging from the PV surplus, kW
    for d, dc in enumerate(data_centres):
        battery = dc.get("battery")
        for t, surplus_w in enumerate(dc.get("pv_surplus_w") or []):
            if surplus_w <= 0:
                continue
            used = []
            if battery:
                charge_pv[d][t] = model.NewIntVar(0, min(battery["power_kw"], surplus_w // 1000), f"bat_pv_{d}_{t}")
                used.append(PCT * 1000 * charge_pv[d][t])
            for s, job in enumerate(jobs):
                running = range(max(0, t - duration[s] + 1), min(t, horizon[d] - duration[s]) + 1)
                if not running or not job.get("it_w"):
                    continue
                share = model.NewIntVar(0, PCT, f"pv_{s}_{d}_{t}")
                model.Add(share <= PCT * sum(x[d][s][i] for i in running))
                pv[s][(d, t)] = share
                used.append(round(job["it_w"] * dc.get("pue_job", 1.0)) * share)
            if used:
                model.Add(sum(used) <= PCT * surplus_w)

    # On-site batteries (optional per data centre: `battery` and `base_load_kw`). Per slot: charging
    # from the PV surplus (above) and, if allowed, from the grid, and discharging into the site's load,
    # which is never wasted because the base load exceeds the battery's power. The state of charge is in
    # units of 1/200 kWh (1 kW for half an hour is 100 units), efficiency applies on charging, and the
    # battery may not end the horizon below its starting charge. Grid charging costs, and discharging
    # saves, the slot's carbon and price at the battery's own weights, in the units of the job terms: a
    # job's term for one slot is CI x PCT x weight whatever its size, so a battery kW is valued like a
    # kW of the average job.
    battery_terms, battery_vars = [], {}
    if any(dc.get("battery") for dc in data_centres):
        job_kw = [job["it_w"] / 1000 * sum(dc.get("pue_job", 1.0) for dc in data_centres) / num_dcs
                  for job in jobs if job.get("it_w")]
        reference_kw = sum(job_kw) / len(job_kw) if job_kw else 1.0
    for d, dc in enumerate(data_centres):
        battery = dc.get("battery")
        if not battery:
            continue
        T = horizon[d]
        max_kw = battery["power_kw"]
        base_load = dc.get("base_load_kw")
        max_discharge_kw = min(max_kw, int(min(base_load))) if base_load else max_kw
        capacity = round(battery["capacity_kwh"] * 200)
        efficiency = round(battery["efficiency"] * 100)
        charge_grid = [model.NewIntVar(0, max_kw if battery["grid_charging"] else 0, f"bat_grid_{d}_{t}") for t in range(T)]
        discharge = [model.NewIntVar(0, max_discharge_kw, f"bat_dis_{d}_{t}") for t in range(T)]
        soc = [model.NewIntVar(0, capacity, f"bat_soc_{d}_{t}") for t in range(T + 1)]
        model.Add(soc[0] == min(capacity, round(battery["soc_kwh"] * 200)))
        for t in range(T):
            from_pv = charge_pv[d].get(t, 0)
            model.Add(charge_grid[t] + from_pv <= max_kw)
            model.Add(soc[t + 1] == soc[t] + efficiency * (charge_grid[t] + from_pv) - 100 * discharge[t])
        model.Add(soc[T] >= soc[0])
        carbon_w, cost_w = _weight(battery["carbon_weight"]), _weight(battery["cost_weight"])
        for t in range(T):
            coefficient = (dc["forecasted_ci"][t] * carbon_w + dc["forecasted_price"][t] * cost_w) * PCT / reference_kw
            if round(coefficient):
                battery_terms.append(round(coefficient) * (charge_grid[t] - discharge[t]))
            # 1 unit per kW moved: the battery doesn't cycle where that gains nothing, and charging and
            # discharging in the same slot (which only loses energy) is always worse than neither
            battery_terms.append(charge_grid[t] + charge_pv[d].get(t, 0) + discharge[t])
        battery_vars[d] = (charge_grid, discharge, soc)

    # Each job's carbon intensity and price summed over its slots (x PCT, less the PV-covered share).
    # Agile prices can be negative, so the cost sums' bounds span negative and positive prices.
    all_ci = [v for dc in data_centres for v in dc["forecasted_ci"]]
    all_prices = [p for dc in data_centres for p in dc["forecasted_price"]]
    carbon_sum = [model.NewIntVar(0, PCT * sum(all_ci), f"carbon_{s}_sum") for s in range(num_jobs)]
    cost_sum = [model.NewIntVar(PCT * sum(min(0, p) for p in all_prices), PCT * sum(max(0, p) for p in all_prices),
                                f"cost_{s}_sum") for s in range(num_jobs)]

    for s in range(num_jobs):
        for total, key in ((carbon_sum[s], "forecasted_ci"), (cost_sum[s], "forecasted_price")):
            values = [dc[key] for dc in data_centres]
            model.Add(total == sum(
                PCT * values[d][t] * x[d][s][i]
                for d in range(num_dcs)
                for i in start_slots(d, s)
                for t in range(i, min(i + duration[s], horizon[d]))
            ) - sum(values[d][t] * share for (d, t), share in pv[s].items()))

    # Objective: weighted carbon and cost of every job, earlier starts for higher priorities, and the
    # batteries' grid charging less their discharging
    model.Minimize(
        sum(carbon_sum[s] * _weight(job["carbon_weight"])
            + cost_sum[s] * _weight(job["cost_weight"])
            + WEIGHT_SCALE * PCT * start_time[s] * job["priority"]
            for s, job in enumerate(jobs))
        + sum(battery_terms)
    )

    # Solve within SOLVER_TIME_LIMIT_S (the best plan found by then if not proven optimal), stopping once
    # within SOLVER_RELATIVE_GAP of optimal: with batteries, proving the last fraction of a percent can
    # take far longer than finding the plan.
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = float(os.getenv("SOLVER_TIME_LIMIT_S", "30"))
    solver.parameters.num_workers = int(os.getenv("SOLVER_WORKERS", "8"))
    solver.parameters.relative_gap_limit = float(os.getenv("SOLVER_RELATIVE_GAP", "0.001"))
    status = solver.Solve(model)

    if status == cp_model.FEASIBLE:
        gap = abs(solver.ObjectiveValue() - solver.BestObjectiveBound()) / max(1.0, abs(solver.ObjectiveValue()))
        print(f"Solver: stopped after {solver.WallTime():.1f} s, best plan within {100 * gap:.2f} % of optimal",
              file=sys.stderr)
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return None

    results = []
    for s, job in enumerate(jobs):
        for d, dc in enumerate(data_centres):
            for i in start_slots(d, s):
                if solver.Value(x[d][s][i]) != 1:
                    continue
                slots = range(i, min(i + duration[s], horizon[d]))
                # share of each slot's power from the grid, not covered by on-site PV (1.0 without PV)
                grid = [1 - solver.Value(pv[s][(d, t)]) / PCT if (d, t) in pv[s] else 1.0 for t in slots]
                ci_slice = [round(dc["forecasted_ci"][t] * g) for t, g in zip(slots, grid)]
                price_slice = [dc["forecasted_price"][t] * g for t, g in zip(slots, grid)]
                pv_share = 1 - sum(grid) / len(grid)
                results.append((d, i, ci_slice, sum(ci_slice), price_slice, sum(price_slice),
                                job["priority"], job["mode"], pv_share))

    # Battery plans go back on their data centres (state of charge at the start of each slot and at the
    # end of the horizon)
    for d, (charge_grid, discharge, soc) in battery_vars.items():
        data_centres[d]["battery_plan"] = {
            "charge_pv_kw": [solver.Value(charge_pv[d][t]) if t in charge_pv[d] else 0 for t in range(len(charge_grid))],
            "charge_grid_kw": [solver.Value(v) for v in charge_grid],
            "discharge_kw": [solver.Value(v) for v in discharge],
            "soc_kwh": [solver.Value(v) / 200 for v in soc],
        }
    return results
