import os, sys
from pathlib import Path

os.environ.update(
    OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="2", MPLBACKEND="Agg"
)
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from credit.data import audit
from credit.pipelines import verify
from credit.evaluate import benchmark
from validation import run as validate
from credit.explain import run as explain
from reporting import run as report

if __name__ == "__main__":
    for phase, work in enumerate(
        [audit, verify, benchmark, validate, explain, report], 1
    ):
        print(f"Phase {phase}: {work.__module__}", flush=True)
        work()
