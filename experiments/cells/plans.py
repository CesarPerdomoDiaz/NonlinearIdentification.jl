"""Write the four plans for examples/physical_study.jl next to the folder of the visits.

    python plans.py STUDY        reads STUDY/visits, writes STUDY/coverage_23.toml and three transfer plans
"""
import sys
from pathlib import Path
from extract import HORIZON, PULSES, SAMPLES, cells

STUDIES = {"coverage_23": ("assessment", 23), "transfer_23": ("transfer", 23),
           "transfer_10": ("transfer", 10), "transfer_45": ("transfer", 45)}
HEAD = '''name = "Terminal voltage of battery cells: {title}"
clock = "battery tester: seconds since the pulse began"
period_s = 1.0
time_tolerance_s = 0.25
samples = {samples}
visits = {visits}
horizon = {horizon}
level = "9/10"
limit = 10.0
time = "time_s"
outputs = ["voltage_V"]
output_units = ["V"]
output_positive = ["terminal voltage"]
output_delay = 0
scales = [0.001]
inputs = ["current_A", "planned_A"]
input_units = ["A", "A"]
input_positive = ["charges the cell", "charges the cell (set by the programme for 10 s later)"]
input_delay = 0

[[candidates]]
name = "affine"
outputs_back = [0]
inputs_back = [0]
degree = 1

[[candidates]]
name = "affine_5s"
outputs_back = [0, 5]
inputs_back = [0, 5]
degree = 1

[[candidates]]
name = "quadratic_5s"
outputs_back = [0, 5]
inputs_back = [0, 5]
degree = 2
'''


def records(role, temperature, as_role):
    for c in cells(role):
        name = f"S{c['stage']}_{c['cell']}"
        for visit, (label, thirds) in enumerate(PULSES.items(), 1):
            yield (f'\n[[records]]\nfile = "visits/{name}_T{temperature}_{label}.csv"\nunit = "{name}"\nvisit = {visit}\n'
                   f'role = "{as_role}"\ncondition = "{c["lab"]} at {temperature} degC with {thirds:+d}/3 of the rated current first"\n')


def plan(name):
    role, temperature = STUDIES[name]
    return HEAD.format(title=name.replace("_", " at ") + " degC", samples=SAMPLES, visits=len(PULSES), horizon=HORIZON) + "".join(
        [*records("development", 23, "development"), *records("calibration", 23, "calibration"), *records(role, temperature, "assessment")])


if __name__ == "__main__":
    for name in STUDIES:
        Path(sys.argv[1], f"{name}.toml").write_text(plan(name), encoding="utf-8", newline="\n")
