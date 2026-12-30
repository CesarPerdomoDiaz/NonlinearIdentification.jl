"""Run spent one-window entry points, with unmodified assertions."""
from contextlib import redirect_stdout
from pathlib import Path
import runpy
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples"
LOG = ROOT / "outputs" / "closed_loop"
STUDIES = ("saturation", "aggregate", "memory", "effect_size", "dwell")
REFERENCE = ("noise_oracle", "noise_timing", "reference_test", "blocks")

if __name__ == "__main__":
    if not __debug__ or sys.argv[1:] not in ([], ["--reference"]):
        raise SystemExit("Use Python without -O and with optional --reference only")
    sys.path.insert(0, str(EXAMPLES))
    LOG.mkdir(exist_ok=True, parents=True)
    for study in (REFERENCE if sys.argv[1:] else STUDIES):
        script = "feedback_" + study + ".py"
        start = time.perf_counter()
        with (LOG / (script + ".txt")).open("w", encoding="utf-8") as output:
            with redirect_stdout(output):
                runpy.run_path(str(EXAMPLES / script), run_name="__main__")
        print(script, f"{time.perf_counter() - start:.2f} s", flush=True)
