# Recovering a friction curve under feedback

**[Results on all 16 synthetic devices](results.md)** · 13 joint successes and
three failures.

How much can a known spring and mass tell us about an unknown force
law when the controller keeps correcting the motion? A fit may track
position well yet recover a poor force curve. This study scores both.

Evidence: **synthetic evidence**. 16 simulated devices, assessed once. No field deployment.

Start with the [engineering example](greybox/docs/servo_friction.md).
Four synthetic calibration records exercise the package's simulation
residuals and bounded fitting. The [training walkthrough](greybox/README.md)
uses no hidden cases. The benchmark is opt-in. It adds no library
dependency. The example is an experiment in grey-box identification,
without a field deployment or neural correction.

## What is frozen

- The [device protocol](greybox/docs/servo_friction_protocol.md)
  defines the data generator, five laws, four arms, force and position
  targets, failure rules and one joint decision across 16 devices.
- The [independent numerical contract](greybox/docs/servo_verifier.md)
  specifies permitted information, units and checks. Its reference
  implementation uses a separate bounded optimizer and implicit
  derivatives. It receives each allowed packet in sequence.
- The [driver](servo_batch/README.md) checks registration, binds
  packet hashes and keeps the outcome gate closed through independent
  comparison. The distributed anchor is disabled. Never run from an
  earlier registration to repeat an exposure.
- The [inventory](../../docs/assessment_inventory.md) gives the study
  status. Training and mock runs are software checks only.

These pages and programs are kept as they were registered. Their instructions belong to the finished run. The roles that they name, such as a
coordinator, are [steps inside this project](../../docs/EVIDENCE.md).

## Independent software checks

The independent writer
uses Python 3.13.5, NumPy 2.4.6 and SciPy 1.17.1. From
`servo_independent` run `python -I -B test_servo.py -v` and
`python -I -B test_blind_writer.py -v`. The two programs exercise
invented inputs only. The saved source and runtime manifests identify
the frozen implementation.

Run the [stage tests](servo_batch/README.md) separately. Their echoed
mock predictions test packet handling, denominators and rejection
paths. Only predictions from the independent solver can verify a
registered comparison. Hashes document the inputs and order of events.
