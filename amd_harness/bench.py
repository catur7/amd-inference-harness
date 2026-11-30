import argparse
import asyncio
import contextlib
import hashlib
import json
import math
import os
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from urllib.parse import urlsplit

from aiohttp import ClientError, ClientSession, ClientTimeout, TCPConnector


@dataclass(frozen=True, slots=True)
class Request:
    request_id: int
    offset_s: float
    traffic: str
    prompt: str
    max_tokens: int


def make_trace(count: int, rps: float, seed: int) -> list[Request]:
    rng = random.Random(seed)
    trace = []
    offset = 0.0
    records = [
        "Inventaris aktif diperiksa setiap Jumat oleh tim yang berbeda.",
        "Perubahan jadwal dicatat sebelum laporan dikirim ke penanggung jawab.",
        "Catatan lama dipindahkan setelah proses pengecekan selesai.",
        "Laporan berikutnya memuat status tugas dan waktu penyelesaiannya.",
    ]
    for number in range(count):
        if number:
            offset += rng.expovariate(rps)
        traffic = "batch" if number % 4 == 0 else "interactive"
        nonce = f"Catatan {rng.getrandbits(48):012x}. "
        if traffic == "batch":
            document = "\n".join(f"{i + 1}. {rng.choice(records)}" for i in range(180))
            prompt = nonce + "Ringkas isi catatan berikut dan tulis tiga tindak lanjut.\n" + document
            max_tokens = 160
        else:
            prompt = nonce + "Usulkan dua langkah untuk menyusun jadwal kerja tim kecil."
            max_tokens = 48
        trace.append(Request(number, offset, traffic, prompt, max_tokens))
    return trace


def delta_kind(payload: dict) -> tuple[bool, bool]:
    choices = payload.get("choices") or []
    if not choices:
        return False, False
    delta = choices[0].get("delta") or {}
    visible = bool(delta.get("content") or delta.get("tool_calls") or delta.get("function_call"))
    started = visible or bool(delta.get("reasoning_content") or delta.get("reasoning"))
    return started, visible


async def event_data(content):
    lines = []
    async for line in content:
        line = line.rstrip(b"\r\n")
        if line.startswith(b"data:"):
            lines.append(line[5:].lstrip(b" "))
        elif not line and lines:
            yield b"\n".join(lines)
            lines.clear()


async def request_completion(
    client: ClientSession, url: str, model: str, spec: Request, start: float
) -> dict:
    loop = asyncio.get_running_loop()
    await asyncio.sleep(max(0, start + spec.offset_s - loop.time()))
    sent = loop.time()
    result = {
        "request_id": spec.request_id,
        "traffic": spec.traffic,
        "arrival_offset_ms": round(spec.offset_s * 1000, 3),
        "send_lag_ms": round(max(0, sent - start - spec.offset_s) * 1000, 3),
        "prompt_bytes": len(spec.prompt.encode()),
        "status": None,
        "error": None,
        "ttft_ms": None,
        "first_visible_ms": None,
        "chunk_gaps_ms": [],
        "usage": None,
    }
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": spec.prompt}],
        "max_tokens": spec.max_tokens,
        "temperature": 0,
        "stream": True,
        "stream_options": {"include_usage": True},
        "cache_prompt": False,
    }
    previous = None
    done = False
    try:
        async with client.post(
            url, json=payload, headers={"X-Harness-Class": spec.traffic}, allow_redirects=False
        ) as response:
            result["status"] = response.status
            if response.status >= 300:
                result["error"] = f"http_{response.status}"
                try:
                    detail = json.loads(await response.content.read(4096))
                    result["error"] = detail.get("error", {}).get("code") or result["error"]
                except (ValueError, AttributeError):
                    pass
            elif response.content_type != "text/event-stream":
                result["error"] = "expected_event_stream"
            else:
                async for data in event_data(response.content):
                    if data == b"[DONE]":
                        done = True
                        break
                    event = json.loads(data)
                    if event.get("error"):
                        result["error"] = "stream_error"
                        break
                    if event.get("usage"):
                        result["usage"] = event["usage"]
                    started, visible = delta_kind(event)
                    now = loop.time()
                    if started:
                        if previous is None:
                            result["ttft_ms"] = (now - sent) * 1000
                        else:
                            result["chunk_gaps_ms"].append((now - previous) * 1000)
                        previous = now
                    if visible and result["first_visible_ms"] is None:
                        result["first_visible_ms"] = (now - sent) * 1000
                if not done and result["error"] is None:
                    result["error"] = "incomplete_stream"
                if done and result["ttft_ms"] is None:
                    result["error"] = "empty_completion"
    except (ClientError, TimeoutError, ValueError, AttributeError, TypeError, IndexError) as exc:
        result["error"] = type(exc).__name__
    result["elapsed_ms"] = (loop.time() - sent) * 1000
    return result


def percentile(samples: list[float], probability: float) -> float | None:
    if not samples:
        return None
    rank = math.ceil(len(samples) * probability) - 1
    return round(sorted(samples)[rank], 2)


def summarize(rows: list[dict], duration: float, slo_ms: float) -> dict:
    output = {"duration_s": round(duration, 3)}
    for traffic in ("all", "interactive", "batch"):
        group = [row for row in rows if traffic == "all" or row["traffic"] == traffic]
        good = [row for row in group if row["error"] is None]
        output[traffic] = {
            "requests": len(group),
            "successful": len(good),
            "with_visible_output": sum(row["first_visible_ms"] is not None for row in good),
            "failure_counts": {},
            "successful_requests_per_second": round(len(good) / duration, 3),
            "p50_ttft_ms": percentile([row["ttft_ms"] for row in good], 0.50),
            "p95_ttft_ms": percentile([row["ttft_ms"] for row in good], 0.95),
            "p95_first_visible_ms": percentile(
                [row["first_visible_ms"] for row in good if row["first_visible_ms"] is not None],
                0.95,
            ),
            "p95_stream_chunk_gap_ms": percentile(
                [gap for row in good for gap in row["chunk_gaps_ms"]], 0.95
            ),
            "p95_completion_ms": percentile([row["elapsed_ms"] for row in good], 0.95),
        }
        failures = output[traffic]["failure_counts"]
        for row in group:
            if row["error"] is not None:
                key = str(row["error"])
                failures[key] = failures.get(key, 0) + 1

    interactive = output["interactive"]
    passed = sum(
        row["traffic"] == "interactive"
        and row["error"] is None
        and row["ttft_ms"] <= slo_ms
        for row in rows
    )
    interactive["ttft_slo_ms"] = slo_ms
    interactive["within_slo"] = passed
    interactive["within_slo_fraction"] = (
        round(passed / interactive["requests"], 4) if interactive["requests"] else None
    )
    return output


async def sample_gateway(client: ClientSession, base_url: str, start: float, samples: list):
    loop = asyncio.get_running_loop()
    while True:
        try:
            async with client.get(
                base_url + "/health", timeout=ClientTimeout(total=1), allow_redirects=False
            ) as response:
                if response.status == 200:
                    status = await response.json()
                    if isinstance(status, dict) and "admission" in status and "memory" in status:
                        samples.append({"elapsed_ms": (loop.time() - start) * 1000, **status})
        except (ClientError, TimeoutError, ValueError, TypeError):
            pass
        await asyncio.sleep(1)


async def replay(
    base_url: str, model: str, trace: list[Request], timeout: float, slo_ms: float,
    *, telemetry: bool = False,
) -> dict:
    base_url = base_url.rstrip("/")
    url = base_url + "/v1/chat/completions"
    api_key = os.environ.get("HARNESS_BENCH_API_KEY")
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    async with ClientSession(
        connector=TCPConnector(limit=0),
        timeout=ClientTimeout(total=timeout),
        headers=headers,
    ) as client:
        loop = asyncio.get_running_loop()
        start = loop.time()
        samples = []
        monitor = (
            asyncio.create_task(sample_gateway(client, base_url, start, samples))
            if telemetry else None
        )
        try:
            rows = await asyncio.gather(
                *(request_completion(client, url, model, item, start) for item in trace)
            )
        finally:
            if monitor is not None:
                monitor.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await monitor
        duration = loop.time() - start
    return {"summary": summarize(rows, duration, slo_ms), "requests": rows, "telemetry": samples}


async def run(args) -> int:
    trace = make_trace(args.requests, args.rps, args.seed)
    trace_hash = hashlib.sha256(
        json.dumps([asdict(item) for item in trace], sort_keys=True).encode()
    ).hexdigest()
    report = {
        "trace": {
            "sha256": trace_hash,
            "seed": args.seed,
            "requests": args.requests,
            "offered_rps": args.rps,
            "model": args.model,
            "timeout_s": args.timeout,
            "interactive_slo_ms": args.interactive_slo_ms,
        },
        "targets": {},
    }
    for name, base_url in args.target:
        report["targets"][name] = {
            "url": base_url,
            **await replay(
                base_url, args.model, trace, args.timeout, args.interactive_slo_ms,
                telemetry=args.telemetry,
            ),
        }
    print(json.dumps({
        "trace": report["trace"],
        "targets": {name: data["summary"] for name, data in report["targets"].items()},
    }, indent=2))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2) + "\n")
    return int(any(data["summary"]["all"]["failure_counts"] for data in report["targets"].values()))


def target(value: str) -> tuple[str, str]:
    name, separator, url = value.partition("=")
    parsed = urlsplit(url)
    if not (separator and name and parsed.scheme in {"http", "https"} and parsed.hostname) or (
        parsed.username or parsed.password or parsed.query or parsed.fragment
        or parsed.path not in {"", "/"}
    ):
        raise argparse.ArgumentTypeError("use NAME=http://HOST:PORT without credentials or path")
    return name, url


def main() -> None:
    parser = argparse.ArgumentParser(description="Replay the same streaming workload against each target.")
    parser.add_argument("--target", type=target, action="append", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--requests", type=int, default=40)
    parser.add_argument("--rps", type=float, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--timeout", type=float, default=360)
    parser.add_argument("--interactive-slo-ms", type=float, default=3000)
    parser.add_argument("--telemetry", action="store_true", help="Record gateway health once per second")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if not 1 <= args.requests <= 5000 or any(
        not math.isfinite(value) or value <= 0
        for value in (args.rps, args.timeout, args.interactive_slo_ms)
    ):
        parser.error("use 1–5000 requests and finite positive RPS, timeout, and SLO")
    if len({name for name, _ in args.target}) != len(args.target):
        parser.error("target names must be unique")
    raise SystemExit(asyncio.run(run(args)))


if __name__ == "__main__":
    main()
