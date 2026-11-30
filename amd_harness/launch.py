"""Start a local llama-server and gateway, then verify streaming inference."""
import argparse
import asyncio
import contextlib
import json
import signal
import socket
import sys
from pathlib import Path

from aiohttp import ClientError, ClientSession, ClientTimeout, web

from .bench import event_data
from .gateway import Config, create_app


async def wait_for_model(client, upstream, engine, timeout):
    async with asyncio.timeout(timeout):
        while engine.returncode is None:
            try:
                async with client.get(upstream + "/health", timeout=ClientTimeout(total=2)) as res:
                    if res.status == 200 and (await res.json()).get("status") == "ok":
                        return
            except (ClientError, TimeoutError):
                pass
            await asyncio.sleep(0.2)
    raise RuntimeError(f"llama-server exited with code {engine.returncode} during startup")


async def first_response(client, endpoint, prompt):
    payload = {
        "model": "local", "messages": [{"role": "user", "content": prompt}],
        "temperature": 0, "max_tokens": 128, "stream": True,
    }
    async with client.post(endpoint + "/v1/chat/completions", json=payload) as res:
        if res.status != 200:
            raise RuntimeError(f"gateway returned HTTP {res.status}: {(await res.text())[:500]}")
        chunks = []
        async for data in event_data(res.content):
            if data == b"[DONE]":
                answer = "".join(chunks).strip()
                if answer:
                    return answer
                raise RuntimeError("model finished without visible output")
            event = json.loads(data)
            if event.get("error"):
                raise RuntimeError(f"inference failed: {event['error']}")
            for choice in event.get("choices", []):
                chunks.append(choice.get("delta", {}).get("content") or "")
    raise RuntimeError("model stream ended before [DONE]")


async def serve(args):
    endpoint = f"http://127.0.0.1:{args.port}"
    # The public port belongs to this runner before we create an inference process.
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        backend_port = sock.getsockname()[1]
        upstream = f"http://127.0.0.1:{backend_port}"
        runner = web.AppRunner(create_app(Config(upstream=upstream, slots=args.slots)),
                               handler_cancellation=True)
        await runner.setup()
        try:
            await web.TCPSite(runner, "127.0.0.1", args.port).start()
        except BaseException:
            await runner.cleanup()
            raise

    try:
        command = [args.server, "-m", str(args.model), "--alias", "local", "--host", "127.0.0.1",
                   "--port", str(backend_port), "--device", args.device,
                   "-ngl", "0" if args.device == "none" else "999",
                   "-np", str(args.slots), "-c", str(args.context), "--no-cache-prompt"]
        if args.ubatch:
            command += ["-ub", str(args.ubatch)]
        if args.batch_size:
            command += ["-b", str(args.batch_size)]
        if args.threads:
            command += ["--threads", str(args.threads)]
        engine = await asyncio.create_subprocess_exec(*command)
        try:
            async with ClientSession(timeout=ClientTimeout(total=args.timeout)) as client:
                await wait_for_model(client, upstream, engine, args.timeout)
                answer = await first_response(client, endpoint, args.prompt)
            print(f"Model reply: {answer}", flush=True)
            if not args.check:
                print(f"Serving at {endpoint}/v1 (model: local). Ctrl+C to stop.", flush=True)
                code = await engine.wait()
                raise RuntimeError(f"llama-server exited with code {code}")
        finally:
            if engine.returncode is None:
                with contextlib.suppress(ProcessLookupError):
                    engine.terminate()
                try:
                    await asyncio.wait_for(engine.wait(), timeout=8)
                except TimeoutError:
                    with contextlib.suppress(ProcessLookupError):
                        engine.kill()
                    await engine.wait()
    finally:
        await runner.cleanup()


async def managed(args):
    loop = asyncio.get_running_loop()
    task = asyncio.current_task()
    loop.add_signal_handler(signal.SIGTERM, task.cancel)
    try:
        await serve(args)
    finally:
        loop.remove_signal_handler(signal.SIGTERM)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server", default="llama-server")
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--device", required=True, help="name from --list-devices, or none for CPU")
    parser.add_argument("--slots", type=int, default=1)
    parser.add_argument("--context", type=int, default=2048, help="total context tokens")
    parser.add_argument("--batch-size", type=int, help="logical batch size")
    parser.add_argument("--ubatch", type=int, help="physical microbatch size")
    parser.add_argument("--threads", type=int)
    parser.add_argument("--port", type=int, default=8081)
    parser.add_argument("--timeout", type=int, default=300)
    parser.add_argument("--prompt", default="What is the capital of France? Answer in one word.")
    parser.add_argument("--check", action="store_true", help="exit after one verified response")
    args = parser.parse_args()
    if args.batch_size is not None and args.batch_size < 1:
        parser.error("batch-size must be positive")
    if args.ubatch is not None and not 1 <= args.ubatch <= (args.batch_size or 2048):
        parser.error("microbatch must fit in the logical batch")
    if not args.model.is_file() or min(args.slots, args.context, args.timeout) < 1:
        parser.error("provide a readable GGUF file and positive slot, context and timeout values")
    if not 1 <= args.port <= 65535 or (args.threads is not None and args.threads < 1):
        parser.error("invalid port or thread count")
    try:
        asyncio.run(managed(args))
    except (KeyboardInterrupt, asyncio.CancelledError):
        sys.exit(130)
    except TimeoutError:
        sys.exit("Timed out waiting for model startup or generation. See llama-server output above.")
    except (OSError, RuntimeError, ClientError) as exc:
        sys.exit(str(exc))


if __name__ == "__main__":
    main()
