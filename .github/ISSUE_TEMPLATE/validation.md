---
name: A test on a real system
about: Report how a model did on recordings of a real device, also if it failed
---

**System and data:** what did you measure, with which sensors and sampling period? Can others get the recordings, and under which terms?

**Plan:** what did you fix *before* you looked at the held-out runs? Name the runs for the fit and those held out, the simple forecast you compare with, and what counts as a success. If you decided something afterwards, say so.

**Result:** the errors of the model and of the simple forecast for each held-out run, in physical units. Include the runs that failed.

**Versions and script:** the output of `] status NonlinearIdentification`, and the terms and the fit that you used.
