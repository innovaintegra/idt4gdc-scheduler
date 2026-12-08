"""Rolling model: the CP-SAT scheduler used to evaluate scheduling by rolling re-planning.

The plan is recomputed as jobs arrive; nodes taken by jobs already running are passed in as reserved
capacity. A job that can't be placed is left unscheduled (at a large cost) instead of making the whole
plan infeasible. See the README for the input fields.
"""
from ._common import cast_to_int, cp_model, estimate_duration  # noqa: F401  (cast_to_int re-exported)

# CP-SAT search settings. By default 8 parallel workers: fast, but each solve can return a different,
# equally good solution, so reruns can differ slightly. set_cp_seed() makes solves repeatable.
_CP_WORKERS = 8
_CP_SEED = None
# Wall-clock limit for one solve, in seconds (None: run until the optimum is proved). A solve that reaches
# the limit returns the best plan found so far.
_CP_TIME_LIMIT_S = None

WEIGHT_SCALE = 1000        # carbon and cost weights are kept to 3 decimal places as integers
# Objective cost of leaving a job unscheduled. It must exceed the cost of running any job in its worst
# placement (weight x WEIGHT_SCALE x the summed intensity or price over its run), so that a job is left
# out only when it cannot be fitted. At 1_000_000 a long job in a carbon-intensive window cost less to
# leave out than to run.
SKIP_PENALTY = 1_000_000_000


def set_cp_seed(seed):
    """Repeatable CP-SAT solves: one search worker and a fixed random seed (slower).
    None restores the default (8 workers, no fixed seed)."""
    global _CP_WORKERS, _CP_SEED
    _CP_SEED = None if seed is None else int(seed)
    _CP_WORKERS = 8 if seed is None else 1


def set_cp_time_limit(seconds):
    """Limit each CP-SAT solve to this many seconds; None removes the limit."""
    global _CP_TIME_LIMIT_S
    _CP_TIME_LIMIT_S = None if seconds is None else float(seconds)


def _normalize_reserved(reserved, num_dcs: int, horizon: int):
    """Reserved nodes as a list of `num_dcs` lists of `horizon` non-negative integers (zeros if None)."""
    if reserved is None:
        return [[0] * horizon for _ in range(num_dcs)]
    if hasattr(reserved, "tolist"):   # numpy arrays
        reserved = reserved.tolist()
    if len(reserved) != num_dcs:
        raise ValueError(f"Reserved usage must have {num_dcs} DCs, got {len(reserved)}")
    out = []
    for d in range(num_dcs):
        row = list(reserved[d])
        if len(row) != horizon:
            raise ValueError(f"Reserved usage row {d} must have horizon={horizon}, got {len(row)}")
        out.append([max(0, int(round(v))) for v in row])
    return out


def _start_limits(job, duration: int, horizon: int):
    """The job's earliest and latest start slot: its `earliest_start` / `latest_start`, clamped to the
    slots from which it can finish within the horizon."""
    last_start = horizon - duration
    earliest = max(0, min(int(job.get("earliest_start", 0)), last_start))
    latest = max(earliest, min(int(job.get("latest_start", last_start)), last_start))
    return earliest, latest


def _weight(value) -> int:
    return int(round(float(value) * WEIGHT_SCALE))


def schedule_jobs(data_centres, jobs, reserved_cpu=None, reserved_gpu=None):
    """Plan the jobs: returns, per job in input order, a tuple
    `(data_centre, start_slot, ci_slice, ci_sum, price_slice, price_sum, priority, mode)`, or
    `(-1, -1, [], 0, [], 0, priority, "UNSCHEDULED")` for a job that couldn't be placed.

    Returns [] if there are no jobs or data centres, and None if the reserved nodes exceed a data
    centre's capacity or no plan is found. `reserved_cpu` / `reserved_gpu` give the nodes already
    busy, per data centre and slot. All data centres must have the same horizon.
    """
    model = cp_model.CpModel()
    num_dcs, num_jobs = len(data_centres), len(jobs)
    if num_dcs == 0 or num_jobs == 0:
        return []

    horizons = [len(dc["forecasted_ci"]) for dc in data_centres]
    if len(set(horizons)) != 1:
        raise ValueError(f"All DC horizons must match. Got: {horizons}")
    horizon = horizons[0]

    reserved_cpu = _normalize_reserved(reserved_cpu, num_dcs, horizon)
    reserved_gpu = _normalize_reserved(reserved_gpu, num_dcs, horizon)
    for d, dc in enumerate(data_centres):
        if max(reserved_cpu[d], default=0) > int(dc["available_cpus"]):
            return None
        if max(reserved_gpu[d], default=0) > int(dc["available_gpus"]):
            return None

    duration = []
    for s, job in enumerate(jobs):
        dur = estimate_duration(job)
        if dur <= 0:
            raise ValueError(f"Job {s} has non-positive duration: {dur}")
        if dur > horizon:
            raise ValueError(f"Job {s} duration {dur} exceeds horizon {horizon}")
        duration.append(dur)
    limits = [_start_limits(job, duration[s], horizon) for s, job in enumerate(jobs)]

    # x[d][s][i]: job s starts at data centre d in slot i
    x = [[[model.NewBoolVar(f"x_{d}_{s}_{i}") for i in range(horizon - duration[s] + 1)] for s in range(num_jobs)]
         for d in range(num_dcs)]
    start_time = [model.NewIntVar(0, horizon - 1, f"start_time_{s}") for s in range(num_jobs)]
    unscheduled = [model.NewBoolVar(f"unscheduled_{s}") for s in range(num_jobs)]

    # Each job starts once within its limits, or is left unscheduled
    for s, job in enumerate(jobs):
        earliest, latest = limits[s]
        if "data_centre" in job and "start_time" in job:      # already confirmed: fixed in place
            d_fixed, t_fixed = int(job["data_centre"]), int(job["start_time"])
            if not 0 <= d_fixed < num_dcs:
                raise ValueError(f"Job {s} fixed data_centre out of range: {d_fixed}")
            if not earliest <= t_fixed <= latest:
                raise ValueError(f"Job {s} fixed start_time={t_fixed} violates slack window "
                                 f"[{earliest},{latest}] (max_start={horizon - duration[s]})")
            model.Add(x[d_fixed][s][t_fixed] == 1)

        for d in range(num_dcs):
            for i in range(horizon - duration[s] + 1):
                if i < earliest or i > latest:
                    model.Add(x[d][s][i] == 0)

        starts = [x[d][s][i] for d in range(num_dcs) for i in range(earliest, latest + 1)]
        slots = [i for d in range(num_dcs) for i in range(earliest, latest + 1)]
        model.Add(sum(starts) + unscheduled[s] == 1)
        # an unscheduled job has no start, so its start time is 0
        model.Add(start_time[s] == sum(slots[k] * starts[k] for k in range(len(starts))))

    # Capacity: in every slot, the nodes used by running jobs fit within each data centre's available
    # nodes less the reserved ones
    for d, dc in enumerate(data_centres):
        for t in range(horizon):
            cpu_use, gpu_use = [], []
            for s, job in enumerate(jobs):
                earliest, latest = limits[s]
                # starts from which job s is still running in slot t
                for i in range(max(earliest, t - duration[s] + 1), min(latest, t) + 1):
                    if job["mode"] == "CPU":
                        cpu_use.append(x[d][s][i] * int(job.get("cpu_nodes", 1)))
                    else:
                        gpu_use.append(x[d][s][i] * int(job.get("gpu_nodes", 1)))
            if cpu_use:
                model.Add(sum(cpu_use) <= max(0, int(dc["available_cpus"]) - reserved_cpu[d][t]))
            if gpu_use:
                model.Add(sum(gpu_use) <= max(0, int(dc["available_gpus"]) - reserved_gpu[d][t]))

    # Each job's carbon intensity and price summed over its slots
    ci_upper = int(sum(sum(dc["forecasted_ci"]) for dc in data_centres))
    price_upper = int(sum(sum(dc["forecasted_price"]) for dc in data_centres))
    carbon_sum = [model.NewIntVar(0, ci_upper, f"carbon_{s}_sum") for s in range(num_jobs)]
    cost_sum = [model.NewIntVar(0, price_upper, f"cost_{s}_sum") for s in range(num_jobs)]
    for s in range(num_jobs):
        earliest, latest = limits[s]
        carbon_terms, cost_terms = [], []
        for dc_vars, dc in zip(x, data_centres):
            for i in range(earliest, latest + 1):
                carbon_terms.append(int(sum(dc["forecasted_ci"][i:i + duration[s]])) * dc_vars[s][i])
                cost_terms.append(int(sum(dc["forecasted_price"][i:i + duration[s]])) * dc_vars[s][i])
        model.Add(carbon_sum[s] == sum(carbon_terms))
        model.Add(cost_sum[s] == sum(cost_terms))

    # Objective: weighted carbon and cost, earlier starts for higher priorities, and a large penalty
    # for each unscheduled job
    model.Minimize(sum(
        carbon_sum[s] * _weight(job.get("carbon_weight", 0.0))
        + cost_sum[s] * _weight(job.get("cost_weight", 0.0))
        + start_time[s] * int(job.get("priority", 0))
        + unscheduled[s] * SKIP_PENALTY
        for s, job in enumerate(jobs)
    ))

    print(f"Solving {num_jobs} jobs on {num_dcs} DCs with horizon {horizon}...")
    solver = cp_model.CpSolver()
    solver.parameters.num_search_workers = _CP_WORKERS
    if _CP_SEED is not None:
        solver.parameters.random_seed = _CP_SEED
    if _CP_TIME_LIMIT_S is not None:
        solver.parameters.max_time_in_seconds = _CP_TIME_LIMIT_S
    status = solver.Solve(model)
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return None

    results = []
    for s, job in enumerate(jobs):
        priority = int(job.get("priority", 0))
        if solver.Value(unscheduled[s]) == 1:
            results.append((-1, -1, [], 0, [], 0, priority, "UNSCHEDULED"))
            continue
        earliest, latest = limits[s]
        d, i = next((d, i) for d in range(num_dcs) for i in range(earliest, latest + 1)
                    if solver.Value(x[d][s][i]) == 1)
        ci_slice = data_centres[d]["forecasted_ci"][i:i + duration[s]]
        price_slice = data_centres[d]["forecasted_price"][i:i + duration[s]]
        results.append((d, i, ci_slice, sum(ci_slice), price_slice, sum(price_slice), priority, job["mode"]))
    return results
