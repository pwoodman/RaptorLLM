"""Adapter for the offline Blood KV tools. Send one batch per comparison."""

import json
from pathlib import Path
import subprocess


def calculate(executable, data, *args):
    proc = subprocess.run([Path(executable).resolve(strict=True), *args],
                          input=json.dumps(data, allow_nan=False).encode(),
                          stdout=subprocess.PIPE, check=True)
    return json.loads(proc.stdout)
