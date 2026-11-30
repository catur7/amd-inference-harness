from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(slots=True)
class MemorySample:
    available_mib: float | None = None
    psi_some_avg10: float | None = None

    def report(self) -> dict:
        return asdict(self)


def read_memory(proc: Path = Path("/proc")) -> MemorySample:
    sample = MemorySample()
    try:
        for line in (proc / "meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                sample.available_mib = int(line.split()[1]) / 1024
                break
    except (OSError, ValueError, IndexError):
        pass

    try:
        for line in (proc / "pressure/memory").read_text().splitlines():
            if line.startswith("some "):
                values = dict(item.split("=", 1) for item in line.split()[1:])
                sample.psi_some_avg10 = float(values["avg10"])
                break
    except (OSError, ValueError, KeyError):
        pass
    return sample


def is_under_pressure(
    sample: MemorySample,
    was_under_pressure: bool,
    memory_low: float,
    memory_recover: float,
    psi_high: float,
    psi_recover: float,
) -> bool:
    has_memory = sample.available_mib is not None
    has_psi = sample.psi_some_avg10 is not None

    if not has_memory and not has_psi:
        return was_under_pressure

    if was_under_pressure:
        available = not has_memory or sample.available_mib >= memory_recover
        stalling = has_psi and sample.psi_some_avg10 > psi_recover
        return not available or stalling

    low_memory = has_memory and sample.available_mib <= memory_low
    high_stall = has_psi and sample.psi_some_avg10 >= psi_high
    return low_memory or high_stall
