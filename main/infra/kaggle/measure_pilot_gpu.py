"""Measure one isolated GPU pilot process, including JAX and renderer memory."""
import argparse
import csv
import json
from pathlib import Path
import subprocess
import time


def sample():
    output = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,memory.total,memory.used,utilization.gpu",
         "--format=csv,noheader,nounits"], text=True, timeout=5,
    )
    rows = list(csv.reader(output.splitlines(), skipinitialspace=True))
    if len(rows) != 1:
        raise RuntimeError("The memory check requires exactly one visible GPU.")
    name, total, used, utilization = rows[0]
    return name, int(total), int(used), int(utilization)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command:
        parser.error("provide the single-parent runner command after --")
    args.output.mkdir(parents=True, exist_ok=False)
    name, total, baseline, _ = sample()
    peak = baseline
    start = time.monotonic()
    with (args.output / "runner.log").open("w") as log, (
        args.output / "gpu.csv"
    ).open("w", newline="") as telemetry:
        writer = csv.writer(telemetry)
        writer.writerow(["seconds", "used_mib", "utilization_percent"])
        with subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT) as runner:
            try:
                while runner.poll() is None:
                    _, _, used, utilization = sample()
                    peak = max(peak, used)
                    writer.writerow([round(time.monotonic() - start, 3), used, utilization])
                    telemetry.flush()
                    time.sleep(0.25)
            finally:
                if runner.poll() is None:
                    runner.kill()
            exit_code = runner.wait()
    summary = dict(gpu=name, total_mib=total, idle_mib=baseline, peak_mib=peak,
                   incremental_peak_mib=peak - baseline, runner_exit_code=exit_code,
                   elapsed_seconds=round(time.monotonic() - start, 3))
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
