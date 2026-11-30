import argparse
import hashlib
import json
import platform
import re
import subprocess
from datetime import datetime, timezone
from pathlib import Path

from .pressure import read_memory


def amd_gpu_memory() -> list[dict]:
    devices = []
    for card in sorted(Path("/sys/class/drm").glob("card*")):
        if not card.name[4:].isdigit():
            continue
        device = card / "device"
        try:
            if (device / "vendor").read_text().strip() != "0x1002":
                continue
        except OSError:
            continue
        sample = {"card": card.name}
        for field in ("mem_info_vram_total", "mem_info_vram_used",
                      "mem_info_gtt_total", "mem_info_gtt_used"):
            try:
                sample[field + "_bytes"] = int((device / field).read_text())
            except (OSError, ValueError):
                continue
        devices.append(sample)
    return devices


def machine_state() -> dict:
    return {"host_memory": read_memory().report(), "amdgpu": amd_gpu_memory()}


def model_artifacts(model: Path, with_hash: bool) -> list[dict]:
    match = re.fullmatch(r"(.*)-(\d{5})-of-(\d{5})\.gguf", model.name)
    if match:
        prefix, first, total = match.groups()
        if int(first) != 1:
            raise ValueError("pass the first shard of a split GGUF")
        paths = [
            model.with_name(f"{prefix}-{index:05d}-of-{total}.gguf")
            for index in range(1, int(total) + 1)
        ]
    else:
        paths = [model]

    records = []
    for path in paths:
        record = {"name": path.name, "size_bytes": path.stat().st_size}
        if with_hash:
            with path.open("rb") as source:
                record["sha256"] = hashlib.file_digest(source, "sha256").hexdigest()
        records.append(record)
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description="Capture llama-bench results and AMD host metadata.")
    parser.add_argument("--bin", required=True, type=Path, help="path to llama-bench")
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--device", required=True, help="device name from llama-bench --list-devices")
    parser.add_argument("--out", required=True, type=Path, help="new directory for this run")
    parser.add_argument("--model-sha256", action="store_true", help="hash every GGUF shard before running")
    parser.add_argument("--repetitions", type=int, default=5)
    args = parser.parse_args()
    if args.repetitions < 1 or not args.bin.is_file() or not args.model.is_file():
        parser.error("provide a llama-bench binary, a GGUF file, and at least one repetition")
    try:
        artifacts = model_artifacts(args.model, args.model_sha256)
        args.out.mkdir(parents=True, exist_ok=False)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))

    binary = str(args.bin.resolve())
    command = [
        binary, "-m", str(args.model.resolve()), "--device", args.device, "-ngl", "999",
        "-p", "512,2048,8192", "-n", "128", "-pg", "2048,256", "-r",
        str(args.repetitions), "-o", "json",
    ]
    metadata = {
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "os": platform.freedesktop_os_release().get("PRETTY_NAME", "Linux"),
        "kernel": platform.release(),
        "arch": platform.machine(),
        "model_files": artifacts,
        "command": command,
        "before": machine_state(),
    }
    with (args.out / "devices.txt").open("w") as devices:
        listing = subprocess.run([binary, "--list-devices"], stdout=devices, stderr=devices)
    exit_code = listing.returncode
    if exit_code == 0:
        with (
            (args.out / "bench.json").open("w") as results,
            (args.out / "stderr.log").open("w") as logs,
        ):
            exit_code = subprocess.run(command, stdout=results, stderr=logs).returncode
    metadata["exit_code"] = exit_code
    metadata["after"] = machine_state()
    (args.out / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    raise SystemExit(exit_code)


if __name__ == "__main__":
    main()
