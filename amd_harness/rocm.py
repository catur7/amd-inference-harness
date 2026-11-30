"""ROCm system inventory and dispatch tracing for a selected llama-bench workload."""
import csv
import shutil
import subprocess
from pathlib import Path


def inventory(directory: Path) -> dict:
    info = {}
    for name, args in (("rocminfo", []), ("hipconfig", ["--version"])):
        path = shutil.which(name)
        info[name] = {"path": path}
        if not path:
            continue
        with (directory / f"{name}.txt").open("w") as log:
            try:
                run = subprocess.run([path, *args], stdout=log, stderr=subprocess.STDOUT, timeout=20)
                info[name]["exit_code"] = run.returncode
            except (OSError, subprocess.TimeoutExpired) as exc:
                info[name]["error"] = str(exc)
    return info


def activity(directory: Path, suffix: str, group: str) -> list[dict]:
    totals = {}
    for path in sorted(directory.rglob("*" + suffix)):
        with path.open(newline="") as source:
            for row in csv.DictReader(source):
                name = row[group]
                ns = int(row["End_Timestamp"]) - int(row["Start_Timestamp"])
                if ns < 0:
                    raise ValueError(f"negative activity duration in {path.name}")
                entry = totals.setdefault(name, {"name": name, "calls": 0, "total_ns": 0})
                entry["calls"] += 1
                entry["total_ns"] += ns
    return sorted(totals.values(), key=lambda item: item["total_ns"], reverse=True)


def trace_phase(directory: Path, executable: str, bench_args: list[str]) -> dict:
    directory.mkdir()
    command = [executable, "--kernel-trace", "--memory-copy-trace", "--output-format", "csv",
               "--output-directory", str(directory.resolve()), "--", *bench_args]
    with (directory / "stdout.log").open("w") as out, (directory / "stderr.log").open("w") as err:
        run = subprocess.run(command, stdout=out, stderr=err)
    if run.returncode:
        raise ValueError(f"rocprofv3 exited with {run.returncode}, see {directory}/stderr.log")
    kernels = activity(directory, "kernel_trace.csv", "Kernel_Name")
    if not kernels:
        raise ValueError(f"no HIP kernel dispatch was recorded in {directory}")
    copies = activity(directory, "memory_copy_trace.csv", "Direction")
    return {"command": command, "kernels": kernels, "memory_copies": copies}
