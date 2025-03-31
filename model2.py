from ortools.sat.python import cp_model


def schedule_jobs(data_centres, jobs):
    model = cp_model.CpModel()
    num_lists = len(data_centres)
    total_jobs = len(jobs)  # Number of jobs to schedule

    # Decision variables
    x = []  # x[d][j][i]: Whether job j in data-centre d starts at time-period i
    for d in range(num_lists):
        ci = data_centres[d]["forecasted_ci"]
        total_length = len(ci)
        x.append([[model.NewBoolVar(f'x_{d}_{j}_{i}') for i in range(total_length - jobs[j]["estimated_duration"] + 1)] for j in
                  range(total_jobs)])

    # Constraints: Each job must start exactly once a data-centre
    for s in range(total_jobs):
        model.Add(sum(x[l][s][i] for l in range(num_lists) for i in range(len(data_centres[l]["forecasted_ci"]) - jobs[s]["estimated_duration"] + 1)) == 1)

    # Ensure jobs do not exceed resource availability in each data-centre
    for d in range(num_lists):
        ci_length = len(data_centres[d]["forecasted_ci"])
        overlap_limit = data_centres[d]["concurrent_jobs"]  # Allowed number of concurrent/overlapping jobs

        for i in range(ci_length):
            overlapping_splices = []
            for s in range(total_jobs):
                for j in range(max(0, i - jobs[s]["estimated_duration"] + 1), min(i + 1, ci_length - jobs[s]["estimated_duration"] + 1)):
                    overlapping_splices.append(x[d][s][j])
            if overlapping_splices:
                model.Add(sum(overlapping_splices) <= overlap_limit)

    # Compute estimated carbon-intensity sums
    carbon_intensity_sums = [model.NewIntVar(0, sum(sum(lst["forecasted_ci"]) for lst in data_centres), f'splice_{s}_sum') for s in
                   range(total_jobs)]

    for s in range(total_jobs):
        splice_sum_expr = sum(
            data_centres[l]["forecasted_ci"][j] * x[l][s][i]
            for l in range(num_lists)
            for i in range(len(data_centres[l]) - jobs[s]["estimated_duration"] + 1)
            for j in range(i, min(i + jobs[s]["estimated_duration"], len(data_centres[l]["forecasted_ci"])))
        )
        model.Add(carbon_intensity_sums[s] == splice_sum_expr)

    # Objective: Minimise total scheduled job carbon-intensity
    model.Minimize(sum(carbon_intensity_sums))

    # Solve the model
    solver = cp_model.CpSolver()
    status = solver.Solve(model)

    if status == cp_model.OPTIMAL or status == cp_model.FEASIBLE:
        results = []
        for s in range(total_jobs):
            for d in range(num_lists):
                for i in range(len(data_centres[d]["forecasted_ci"]) - jobs[s]["estimated_duration"] + 1):
                    if solver.Value(x[d][s][i]) == 1:
                        optimal_splice = data_centres[d]["forecasted_ci"][i:min(i + jobs[s]["estimated_duration"], len(data_centres[d]["forecasted_ci"]))]
                        results.append((d, i, optimal_splice, sum(optimal_splice)))
        return results
    else:
        return None


# int_cycles - duration for execution on CPU
# float_cycles - duration for execution on GPU
# -> estimated duration