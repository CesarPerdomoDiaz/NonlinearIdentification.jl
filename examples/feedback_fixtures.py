"""Reproduce test/feedback_sets.txt using OPENBLAS_NUM_THREADS=1."""
from feedback_projection import sample, SCHEDULE, batch, invert


def emit(forms):
    for form in forms:
        for known in (True, False):
            pieces, flag = invert(form, known)
            assert not flag
            print(" ".join(str(v).replace("inf","Inf") for pair in pieces for v in pair) or "empty")


if __name__ == "__main__":
    r, e = sample(32, 20270109)
    for x, y in ((r, e), (r*.01, e), (r*SCHEDULE, e*SCHEDULE)):
        batch(x, y, audit=emit)
