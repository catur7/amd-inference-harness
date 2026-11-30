import argparse
import hashlib
import json
import platform
import re
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from .pressure import read_memory
from .rocm import inventory, trace_phase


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


def sizes(value: str) -> list[int]:
    try:
        values = [int(item) for item in value.split(",")]
    except ValueError as exc:
        raise argparse.ArgumentTypeError("use comma-separated positive integers") from exc
    if min(values) <= 0:
        raise argparse.ArgumentTypeError("sizes must be positive")
    return values


def compare(rows: list[dict], expected: set[tuple], batches: list[int] | None) -> list[dict]:
    groups = {}
    for row in rows:
        key = (row["n_prompt"], row["n_gen"])
        batch = row["n_ubatch"]
        cases = groups.setdefault(key, {})
        if batch in cases or row["avg_ts"] <= 0 or not row["samples_ns"]:
            raise ValueError(f"invalid or duplicate measurement for {key}, microbatch {batch}")
        cases[batch] = {
            "ubatch": batch, "tokens_per_s": row["avg_ts"],
            "stddev_tokens_per_s": row["stddev_ts"], "samples": len(row["samples_ns"]),
        }
    if set(groups) != expected:
        raise ValueError("incomplete benchmark matrix; inspect bench.json and stderr.log")
    report = []
    for (prompt, generated), cases in sorted(groups.items()):
        if batches and set(cases) != set(batches):
            raise ValueError("missing microbatch measurements")
        ordered = sorted(cases.values(), key=lambda item: item["tokens_per_s"], reverse=True)
        report.append({"prompt_tokens": prompt, "generated_tokens": generated,
                       "fastest_observed_ubatch": ordered[0]["ubatch"], "measurements": ordered})
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Capture llama-bench results and AMD host metadata.")
    parser.add_argument("--bin", required=True, type=Path, help="path to llama-bench")
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--device", required=True, help="device name from llama-bench --list-devices")
    parser.add_argument("--out", required=True, type=Path, help="new directory for this run")
    parser.add_argument("--model-sha256", action="store_true", help="hash every GGUF shard before running")
    parser.add_argument("--repetitions", type=int, default=5)
    parser.add_argument("--prompt-tokens", type=sizes, default=[512, 2048, 8192])
    parser.add_argument("--generate-tokens", type=int, default=128)
    parser.add_argument("--combined", type=sizes, metavar="PROMPT,GEN", default=[2048, 256])
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--ubatch", type=sizes, help="physical microbatch sizes, e.g. 128,256,512")
    parser.add_argument("--threads", type=int)
    parser.add_argument("--hip-trace", type=int, metavar="UBATCH",
                        help="trace prefill and decode in separate reruns at this microbatch")
    args = parser.parse_args()
    if args.repetitions < 1 or not args.bin.is_file() or not args.model.is_file():
        parser.error("provide a llama-bench binary, a GGUF file, and at least one repetition")
    if (args.generate_tokens < 1 or len(args.combined) != 2 or args.batch_size < 1
            or (args.threads is not None and args.threads < 1)
            or len(set(args.prompt_tokens)) != len(args.prompt_tokens)
            or (args.ubatch and (max(args.ubatch) > args.batch_size
                                 or len(set(args.ubatch)) != len(args.ubatch)))):
        parser.error("invalid token or batch sizes; microbatch must fit in the logical batch")
    profiler = None
    if args.hip_trace is not None:
        if not re.fullmatch(r"(ROCm|HIP)\d+", args.device, re.IGNORECASE):
            parser.error("--hip-trace requires a HIP device from llama-bench --list-devices")
        if not 0 < args.hip_trace <= args.batch_size:
            parser.error("trace microbatch must fit in --batch-size")
        if args.ubatch and args.hip_trace not in args.ubatch:
            parser.error("include the trace microbatch in --ubatch")
        args.ubatch = args.ubatch or [args.hip_trace]
        profiler = shutil.which("rocprofv3")
        if not profiler:
            parser.error("rocprofv3 is required for --hip-trace; check your ROCm installation and PATH")
    try:
        artifacts = model_artifacts(args.model, args.model_sha256)
        args.out.mkdir(parents=True, exist_ok=False)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))

    binary = str(args.bin.resolve())
    base = [binary, "-m", str(args.model.resolve()), "--device", args.device,
            "-ngl", "0" if args.device == "none" else "999", "-b", str(args.batch_size)]
    if args.threads:
        base.extend(["-t", str(args.threads)])
    command = base.copy()
    if args.ubatch:
        command.extend(["-ub", ",".join(map(str, args.ubatch))])
    command.extend(["-p", ",".join(map(str, args.prompt_tokens)), "-n", str(args.generate_tokens),
                    "-pg", ",".join(map(str, args.combined)), "-r", str(args.repetitions),
                    "-o", "json"])
    metadata = {
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "os": platform.freedesktop_os_release().get("PRETTY_NAME", "Linux"),
        "kernel": platform.release(),
        "arch": platform.machine(),
        "model_files": artifacts,
        "command": command,
        "before": machine_state(),
    }
    exit_code = 1
    try:
        listing = subprocess.run([binary, "--list-devices"], stdout=subprocess.PIPE,
                                 stderr=subprocess.STDOUT, text=True, errors="replace")
        (args.out / "devices.txt").write_text(listing.stdout)
        if listing.returncode:
            raise ValueError("device enumeration failed, see devices.txt")
        if args.device not in {"none", "auto"}:
            devices = re.findall(r"^\s*([\w.-]+):\s*\S", listing.stdout, re.MULTILINE)
            if any(name not in devices for name in args.device.split("/")):
                raise ValueError(f"{args.device} is not listed in devices.txt")
        if re.fullmatch(r"(ROCm|HIP)\d+", args.device, re.IGNORECASE):
            metadata["rocm"] = inventory(args.out)
        with ((args.out / "bench.json").open("w") as results,
              (args.out / "stderr.log").open("w") as logs):
            run = subprocess.run(command, stdout=results, stderr=logs)
        if run.returncode:
            raise ValueError(f"llama-bench exited with {run.returncode}, see stderr.log")
        expected = {(prompt, 0) for prompt in args.prompt_tokens}
        expected.update([(0, args.generate_tokens), tuple(args.combined)])
        report = compare(json.loads((args.out / "bench.json").read_text()), expected, args.ubatch)
        (args.out / "comparison.json").write_text(json.dumps(report, indent=2) + "\n")
        if profiler:
            for phase, prompt, gen in (("prefill", max(args.prompt_tokens), 0),
                                       ("decode", 0, args.generate_tokens)):
                flags = ["-ub", str(args.hip_trace), "-p", str(prompt), "-n", str(gen),
                         "-r", "1", "-o", "json"]
                directory = args.out / phase
                summary = trace_phase(directory, profiler, base + flags)
                (directory / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        exit_code = 0
    except (OSError, ValueError, KeyError) as exc:
        metadata["error"] = str(exc)
        print(str(exc), file=sys.stderr)
    metadata["exit_code"] = exit_code
    metadata["after"] = machine_state()
    (args.out / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    raise SystemExit(exit_code)


if __name__ == "__main__":
    main()
