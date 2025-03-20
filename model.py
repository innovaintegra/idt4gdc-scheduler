from ortools.sat.python import cp_model

def minimize_multiple_splices_sum(multi_lists, lengths):
    model = cp_model.CpModel()
    num_lists = len(multi_lists)
    total_slices = len(lengths)  # Number of splices

    # Decision variables
    x = []  # x[l][s][i]: Whether splice s in list l starts at index i
    for l in range(num_lists):
        lst = multi_lists[l]
        total_length = len(lst)
        x.append([[model.NewBoolVar(f'x_{l}_{s}_{i}') for i in range(total_length - lengths[s] + 1)] for s in
                  range(total_slices)])

    # Constraints: Each splice must start exactly once in some list
    for s in range(total_slices):
        model.Add(sum(x[l][s][i] for l in range(num_lists) for i in range(len(multi_lists[l]) - lengths[s] + 1)) == 1)

    # Ensure splices do not overlap within the same list
    for l in range(num_lists):
        lst_length = len(multi_lists[l])
        for s1 in range(total_slices):
            for s2 in range(s1 + 1, total_slices):
                for i in range(lst_length - lengths[s1] + 1):
                    for j in range(lst_length - lengths[s2] + 1):
                        if not (i + lengths[s1] <= j or j + lengths[s2] <= i):
                            model.Add(x[l][s1][i] + x[l][s2][j] <= 1)

    # Compute splice sums
    splice_sums = [model.NewIntVar(0, sum(sum(lst) for lst in multi_lists), f'splice_{s}_sum') for s in
                   range(total_slices)]

    for s in range(total_slices):
        splice_sum_expr = sum(
            multi_lists[l][j] * x[l][s][i]
            for l in range(num_lists)
            for i in range(len(multi_lists[l]) - lengths[s] + 1)
            for j in range(i, min(i + lengths[s], len(multi_lists[l])))
        )
        model.Add(splice_sums[s] == splice_sum_expr)

    # Objective: Minimize total splice sum
    model.Minimize(sum(splice_sums))

    # Solve the model
    solver = cp_model.CpSolver()
    status = solver.Solve(model)

    if status == cp_model.OPTIMAL or status == cp_model.FEASIBLE:
        results = []
        for s in range(total_slices):
            for l in range(num_lists):
                for i in range(len(multi_lists[l]) - lengths[s] + 1):
                    if solver.Value(x[l][s][i]) == 1:
                        optimal_splice = multi_lists[l][i:min(i + lengths[s], len(multi_lists[l]))]
                        results.append((l, i, optimal_splice, sum(optimal_splice)))
        return results
    else:
        return None