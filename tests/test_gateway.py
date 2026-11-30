import asyncio
import unittest

from aiohttp import ClientPayloadError, web
from aiohttp.test_utils import AioHTTPTestCase, TestServer

from amd_harness.bench import Request, replay
from amd_harness.gateway import Config, create_app
from amd_harness.pressure import MemorySample


class GatewayTests(AioHTTPTestCase):
    async def get_application(self):
        self.finish = asyncio.Event()
        self.upstream_request = asyncio.Event()
        self.received_auth = None
        self.memory = MemorySample(8192, 0)

        async def upstream_chat(request):
            self.received_auth = request.headers.get("Authorization")
            payload = await request.json()
            self.upstream_request.set()
            behavior = payload.get("behavior")
            if behavior == "error":
                return web.json_response({"error": {"code": "mock_error"}}, status=400)
            if not payload.get("stream"):
                return web.json_response({"choices": [{"message": {"content": "ok"}}]})
            response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
            await response.prepare(request)
            await response.write(b'data: {"choices":[{"delta":{"role":"assistant"}}]}\n\n')
            await response.write(b'data: {"choices":[{"delta":{"reasoning_content":"first"}}]}\n\n')
            if behavior == "partial":
                request.transport.close()
                return response
            if behavior == "hold":
                await self.finish.wait()
            await response.write(b'data: {"choices":[{"delta":{"content":"ok"}}]}\n\n')
            await response.write(b'data: {"usage":{"prompt_tokens":5,"completion_tokens":2}}\n\n')
            await response.write(b"data: [DONE]\n\n")
            return response

        upstream = web.Application()
        upstream.router.add_post("/v1/chat/completions", upstream_chat)
        upstream.router.add_get("/v1/models", self.upstream_models)
        self.upstream = TestServer(upstream, handler_cancellation=True)
        await self.upstream.start_server()
        self.addAsyncCleanup(self.upstream.close)
        config = Config(upstream=str(self.upstream.make_url("/")), slots=1, queue_size=1,
                        queue_timeout=0.05, poll_interval=0.01)
        return create_app(config, sample_memory=lambda: self.memory)

    async def get_server(self, app):
        return TestServer(app, handler_cancellation=True)

    async def upstream_models(self, _request):
        return web.json_response({"data": [{"id": "test"}]})

    async def test_stream_flushes_and_holds_slot_until_eof(self):
        response = await self.client.post(
            "/v1/chat/completions", json={"stream": True, "behavior": "hold"},
            headers={"Authorization": "Bearer local-test"},
        )
        async with response:
            line = await asyncio.wait_for(response.content.readline(), timeout=1)
            self.assertIn(b"assistant", line)
            self.assertEqual(self.received_auth, "Bearer local-test")
            async with self.client.get("/health") as health:
                self.assertEqual((await health.json())["admission"]["active"], 1)
            self.finish.set()
            self.assertIn(b"[DONE]", await response.read())
        async with self.client.get("/health") as health:
            self.assertEqual((await health.json())["admission"]["active"], 0)

    async def test_disconnect_releases_slot_through_http(self):
        response = await self.client.post(
            "/v1/chat/completions", json={"stream": True, "behavior": "hold"}
        )
        await response.content.readline()
        response.close()
        try:
            async with asyncio.timeout(1):
                while True:
                    async with self.client.get("/health") as health:
                        if (await health.json())["admission"]["active"] == 0:
                            break
                    await asyncio.sleep(0.01)
        finally:
            self.finish.set()

    async def test_http_queue_timeout_and_overload(self):
        self.memory = MemorySample(1024, 3)
        async with asyncio.timeout(1):
            while True:
                async with self.client.get("/health") as health:
                    if (await health.json())["admission"]["memory_pressure"]:
                        break
                await asyncio.sleep(0.005)
        batch = {"X-Harness-Class": "batch"}
        pending = asyncio.create_task(
            self.client.post("/v1/chat/completions", json={}, headers=batch)
        )
        async with asyncio.timeout(1):
            while True:
                async with self.client.get("/health") as health:
                    if (await health.json())["admission"]["queued"]:
                        break
                await asyncio.sleep(0)
        async with self.client.post("/v1/chat/completions", json={}, headers=batch) as rejected:
            self.assertEqual(rejected.status, 429)
            self.assertEqual((await rejected.json())["error"]["code"], "queue_full")
        async with await pending as expired:
            self.assertEqual(expired.status, 503)
            self.assertEqual((await expired.json())["error"]["code"], "queue_timeout")

    async def test_incomplete_upstream_stream_closes_downstream(self):
        async with self.client.post(
            "/v1/chat/completions", json={"stream": True, "behavior": "partial"}
        ) as response:
            self.assertEqual(response.status, 200)
            with self.assertRaises(ClientPayloadError):
                await response.read()

    async def test_nonstream_proxy_and_models(self):
        async with self.client.get("/v1/models") as models:
            self.assertEqual((await models.json())["data"][0]["id"], "test")
        async with self.client.post("/v1/chat/completions", json={}) as response:
            self.assertEqual((await response.json())["choices"][0]["message"]["content"], "ok")
        async with self.client.post(
            "/v1/chat/completions", json={"behavior": "error"}
        ) as response:
            self.assertEqual(response.status, 400)
            self.assertEqual((await response.json())["error"]["code"], "mock_error")

    async def test_benchmark_reports_chunks_and_token_usage(self):
        trace = [Request(0, 0, "interactive", "halo", 5)]
        result = await replay(str(self.server.make_url("/")), "test", trace, 2, 1000)
        self.assertEqual(result["summary"]["interactive"]["within_slo"], 1)
        row = result["requests"][0]
        self.assertLessEqual(row["ttft_ms"], row["first_visible_ms"])
        self.assertEqual(row["usage"]["prompt_tokens"], 5)
        self.assertEqual(len(row["chunk_gaps_ms"]), 1)
