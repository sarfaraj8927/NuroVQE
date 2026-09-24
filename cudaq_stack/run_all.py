"""Run the whole CUDA-Q pipeline, stage by stage, then regenerate the report.

    python3 cudaq_stack/run_all.py            # everything
    python3 cudaq_stack/run_all.py 0 1 4      # selected stages

Set ``NEUROVQE_TARGET`` to pin a backend, e.g.::

    NEUROVQE_TARGET=nvidia python3 cudaq_stack/run_all.py 2
"""

from __future__ import annotations

import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
STAGES = {
    "0": "stage0_validate.py",
    "1": "stage1_gradients.py",
    "2": "stage2_search.py",
    "3": "stage3_layout.py",
    "4": "stage4_noise_shots.py",
    "5": "stage5_curve.py",
}


def main(argv):
    wanted = [a for a in argv if a in STAGES] or list(STAGES)
    for key in wanted:
        script = os.path.join(HERE, STAGES[key])
        print(f"\n>>> stage {key}: {STAGES[key]}")
        t0 = time.time()
        rc = subprocess.call([sys.executable, "-u", script])
        print(f"<<< stage {key} finished rc={rc} in {time.time() - t0:.1f}s")
        if rc != 0:
            return rc
    return subprocess.call([sys.executable, "-u",
                            os.path.join(HERE, "make_report.py")])


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
