# Carbon-Conscious Compute Job Scheduling Optimisation

This project focuses on optimising the scheduling of compute jobs across data centers in a way that minimises carbon emissions. Using constraint programming, the solution aims to allocate non-time-critical jobs to data centers with the lowest forecasted carbon intensity at any given time. The model takes into account forecasted carbon emissions, job durations, and available resources to ensure that jobs are scheduled in an environmentally conscious manner.

## Key Features
- **Estimated Job Carbon Intensity:** Carbon emissions are forecasted based on the time of day, job duration, and the location of data centers.
- **Optimisation Model:** The problem is modelled using the CP-SAT solver from OR-tools in Python to minimise carbon emissions.
- **Job Scheduling:** Non-time-critical jobs are allocated to available data center resources based on low carbon intensity periods, ensuring minimal environmental impact.
- **Non-overlapping Job Allocation:** The model ensures that jobs are scheduled in non-overlapping time slots, adhering to constraints.

## Solution Overview
The scheduling problem is broken down into:
1. **Forecasted carbon intensity data** representing intensities for each data center.
2. **Job data** defining the lengths of jobs to be scheduled (with respect to the timeseries interval). 

The **CP-SAT Model** optimises job scheduling by linking job start and end times with emission constraints.

**Objective:** Minimise carbon emissions by selecting jobs during low carbon intensity times.

## Installation
```bash
git clone https://github.com/innovaintegra/idt4gdc-scheduler.git
cd idt4gdc-scheduler
pip install -r requirements.txt
```

## Usage
Run the demo notebook to solve the scheduling problem using the CP-SAT solver. The solver outputs an optimal schedule for job execution, ensuring minimal carbon emissions.

```python
from model2 import schedule_jobs

data_centres = [
    {
        "location": {
            "postcode": "...",
            "latlon": [0.0, 0.0]
        },
        "nodes": [
            {
                "type": "cpu/gpu",
                "available_cores": 0..n,
            }
        ],
        "forecasted_ci": [..., ...]  # gCO²/kWh
    }
]

jobs = [
    {
        "id": "...",
        "estimated_duration": 1..n
    }
]

optimal_schedule = schedule_jobs(data_centres, jobs)
```


For more details on the optimisation model and how it works, check out the corresponding documentation.