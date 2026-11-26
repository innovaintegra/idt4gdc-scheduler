"""Carbon- and cost-aware compute job scheduling across data centres with OR-Tools CP-SAT.

- ``cpsat_scheduler.model.schedule_jobs``: the planning model (time windows, fixed jobs, reserved
  capacity, on-site PV surplus and batteries).
- ``cpsat_scheduler.rolling_model.schedule_jobs``: the model used for rolling re-planning in the
  scheduler evaluation (reserved capacity per slot, jobs may stay unscheduled, repeatable solves).
- ``cpsat_scheduler.data``: regional carbon intensity (NESO) and Octopus Agile price forecasts.
"""
