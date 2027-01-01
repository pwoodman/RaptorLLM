"""Send a whole trace study to the optional offline Blood executable."""

import json
from pathlib import Path
import subprocess


def calculate(executable, calibration, evaluation, jobs, span=0):
    request = dict(calibration=calibration, evaluation=evaluation, jobs=jobs, span=span)
    proc = subprocess.run([Path(executable).resolve(strict=True)], input=json.dumps(request).encode(),
                          stdout=subprocess.PIPE, check=True)
    result = json.loads(proc.stdout)
    if not isinstance(result, list) or len(result) != (len(calibration) if span else len(jobs)):
        raise ValueError("unexpected Blood trace result")
    return result
