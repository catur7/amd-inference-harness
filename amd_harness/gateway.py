import argparse
import asyncio
import contextlib
import json
import logging
import math
from dataclasses import dataclass
from urllib.parse import urlsplit

from aiohttp import ClientError, ClientSession, ClientTimeout, web

from .admission import Admission, QueueExpired, QueueFull
from .pressure import MemorySample, is_under_pressure, read_memory


@dataclass(frozen=True, slots=True)
class Config:
    upstream: str = "http://127.0.0.1:8080"
    mode: str = "adaptive"
    slots: int = 4
    queue_size: int = 32
    queue_timeout: float = 30
    upstream_timeout: float = 300
    batch_age: float = 2
    pressure_batch_slots: int = 0
    memory_low_mib: float = 2048
    memory_recover_mib: float = 4096
    psi_high: float = 2.0
    psi_recover: float = 0.5
    poll_interval: float = 1


def error(status: int, code: str, message: str, *, retry: bool = False) -> web.Response:
    return web.json_response(
        {"error": {"message": message, "type": code, "code": code}},
        status=status,
        headers={"Retry-After": "1"} if retry else None,
    )


def create_app(config: Config, sample_memory=read_memory) -> web.Application:
    app = web.Application(client_max_size=2 * 1024 * 1024)
    admission = Admission(
        config.mode,
        config.slots,
        config.queue_size,
        config.queue_timeout,
        config.batch_age,
        config.pressure_batch_slots,
    )
    latest = MemorySample()
    client: ClientSession

    def update_pressure() -> None:
        nonlocal latest
        latest = sample_memory()
        admission.set_pressure(
            is_under_pressure(
                latest,
                admission.pressure,
                config.memory_low_mib,
                config.memory_recover_mib,
                config.psi_high,
                config.psi_recover,
            )
        )

    async def monitor() -> None:
        while True:
            await asyncio.sleep(config.poll_interval)
            update_pressure()

    async def resources(_app):
        nonlocal client
        async with ClientSession(
            timeout=ClientTimeout(total=config.upstream_timeout, connect=5),
            auto_decompress=False,
        ) as client:
            update_pressure()
            monitor_task = asyncio.create_task(monitor())
            try:
                yield
            finally:
                monitor_task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await monitor_task

    async def forward(request: web.Request, body: bytes | None = None) -> web.StreamResponse:
        headers = {"Accept-Encoding": "identity"}
        for name in ("Accept", "Authorization", "Content-Type", "X-Request-ID"):
            if name in request.headers:
                headers[name] = request.headers[name]
        if body is not None:
            headers["Content-Type"] = "application/json"

        downstream = None
        try:
            url = config.upstream.rstrip("/") + request.path_qs
            async with client.request(
                request.method, url, data=body, headers=headers, allow_redirects=False
            ) as response:
                response_headers = {
                    name: response.headers[name]
                    for name in (
                        "Content-Type",
                        "Content-Encoding",
                        "Cache-Control",
                        "Retry-After",
                        "X-Request-ID",
                    )
                    if name in response.headers
                }
                downstream = web.StreamResponse(status=response.status, headers=response_headers)
                await downstream.prepare(request)
                async for chunk in response.content.iter_any():
                    await downstream.write(chunk)
                await downstream.write_eof()
                return downstream
        except (ClientError, TimeoutError, ConnectionError) as exc:
            if downstream is not None and downstream.prepared:
                # An incomplete SSE stream must not look like a successful completion.
                if request.transport is not None:
                    request.transport.close()
                return downstream
            if isinstance(exc, TimeoutError):
                return error(504, "upstream_timeout", "Inference server timed out.")
            return error(502, "upstream_unavailable", "Inference server unavailable.")

    async def chat(request: web.Request) -> web.StreamResponse:
        traffic = request.headers.get("X-Harness-Class", "interactive").strip().lower()
        if traffic not in {"interactive", "batch"}:
            return error(400, "invalid_class", "Use interactive or batch in X-Harness-Class.")
        try:
            body = await request.read()
            payload = json.loads(body)
            if not isinstance(payload, dict):
                return error(400, "invalid_json", "Expected a JSON object.")
        except (json.JSONDecodeError, UnicodeDecodeError):
            return error(400, "invalid_json", "Expected a JSON object.")
        except web.HTTPRequestEntityTooLarge:
            return error(413, "body_too_large", "Maximum request size is 2 MiB.")

        try:
            async with admission.slot(traffic == "batch"):
                return await forward(request, body)
        except QueueFull:
            return error(429, "queue_full", "Inference queue is full.", retry=True)
        except QueueExpired:
            return error(503, "queue_timeout", "Timed out waiting for an inference slot.", retry=True)

    async def health(_request: web.Request) -> web.Response:
        return web.json_response(
            {"status": "ok", "admission": admission.stats(), "memory": latest.report()}
        )

    app.cleanup_ctx.append(resources)
    app.router.add_get("/health", health)
    app.router.add_get("/v1/models", forward)
    app.router.add_post("/v1/chat/completions", chat)
    return app


def main() -> None:
    parser = argparse.ArgumentParser(description="Local llama-server inference gateway.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8081)
    parser.add_argument("--upstream", default="http://127.0.0.1:8080")
    parser.add_argument("--mode", choices=("fixed", "priority", "adaptive"), default="adaptive")
    parser.add_argument("--slots", type=int, default=4)
    parser.add_argument("--queue-size", type=int, default=32)
    parser.add_argument("--queue-timeout", type=float, default=30)
    parser.add_argument("--upstream-timeout", type=float, default=300)
    parser.add_argument("--batch-age", type=float, default=2)
    parser.add_argument("--pressure-batch-slots", type=int, default=0)
    parser.add_argument("--memory-low-mib", type=float, default=2048)
    parser.add_argument("--memory-recover-mib", type=float, default=4096)
    parser.add_argument("--psi-high", type=float, default=2)
    parser.add_argument("--psi-recover", type=float, default=0.5)
    parser.add_argument("--poll-interval", type=float, default=1)
    args = parser.parse_args()
    upstream = urlsplit(args.upstream)
    if upstream.scheme not in {"http", "https"} or not upstream.hostname or (
        upstream.username or upstream.password or upstream.query or upstream.fragment
        or upstream.path not in {"", "/"}
    ):
        parser.error("--upstream must be an HTTP(S) origin, without credentials, path, or query")
    if args.slots < 1 or args.queue_size < 0 or not 1 <= args.port <= 65535:
        parser.error("slots and port must be positive, queue-size must be nonnegative")
    if not 0 <= args.pressure_batch_slots <= args.slots:
        parser.error("--pressure-batch-slots must be between zero and --slots")
    time_limits = (args.queue_timeout, args.upstream_timeout, args.poll_interval)
    if not all(math.isfinite(limit) and limit > 0 for limit in time_limits):
        parser.error("timeouts and poll interval must be positive")
    if not (
        0 <= args.batch_age < math.inf
        and 0 <= args.memory_low_mib < args.memory_recover_mib < math.inf
    ):
        parser.error("batch age and memory thresholds must be ordered and nonnegative")
    if not 0 <= args.psi_recover < args.psi_high <= 100:
        parser.error("PSI thresholds must satisfy 0 <= recover < high <= 100")

    options = vars(args).copy()
    del options["host"], options["port"]
    logging.basicConfig(level=logging.INFO)
    web.run_app(
        create_app(Config(**options)),
        host=args.host,
        port=args.port,
        handler_cancellation=True,
    )


if __name__ == "__main__":
    main()
