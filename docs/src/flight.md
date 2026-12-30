# Flight experiment

The worked [TU Delft dataset](https://doi.org/10.4121/19376174) contains measured steering, apparent speed and heading on a tethered kite. The example uses traction segments of one 2019 flight with [Kitepower](https://thekitepower.com/). This is an archived analysis of one flight. Cycles 56–65 were
used for validation and 66–87 for one frozen evaluation. All of 56–87 stay closed. Do not recover, access or reuse them. The descriptions below
explain the existing development results.

Evidence: **unresolved**. Development results from one flight, reconstructed from recorded inputs. They do not establish performance on another flight.

The selected equation reads the apparent speed at the target sample itself and
steering up to one sample earlier. `input_requirements(model; horizon=5)` makes
this explicit. At 10 Hz, a five-step prediction needs the speed up to 0.5 s and
the steering up to 0.4 s after the origin. Even one step needs a speed that has
not been measured yet. The reported errors therefore describe a reconstruction
from recorded inputs. A controller would need separately issued speed forecasts
and steering commands.

The script chooses one delay per simple model from training cycles 1–40. It then scores the same eligible rows of cycles 41–55. The eight-term finite impulse response equation uses measured speed and realized steering. It needs no past rate in its retained equation. The nonlinear autoregression has lower one-step error on development, yet larger recursive error. Prediction in this study assumes recorded inputs throughout the horizon.

The full tutorial in `examples/kite/README.md` explains tangent-plane heading, the wrapped backward derivative, nonlinearity, the timed split, initial conditions, paired block intervals and sensitivity to timing. The example ships an extract of the measurements of cycles 1–55, never an aggregate raw flight file. Read the original attribution before distributing results.

Data by M. Schelbergen, R. Schmehl, B. Buchholz, J. Breuer and J. Peschel, TU Delft and Kitepower B.V. The [source](https://github.com/awegroup/Flightdata08102019/tree/d5a8c1b17fdeaa2ed817501f55ed636a4731ee63) is [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The example selects and combines traction rows from individual cycles, retains seven columns, adds the cycle index, differences heading and estimates new models. No endorsement is implied.
