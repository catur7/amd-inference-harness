import asyncio
import tempfile
import unittest
from pathlib import Path

from amd_harness.admission import Admission, QueueExpired, QueueFull
from amd_harness.pressure import MemorySample, is_under_pressure, read_memory


class AdmissionTests(unittest.IsolatedAsyncioTestCase):
    async def test_batch_held_until_pressure_recovers(self):
        admission = Admission("adaptive", 2, 2, 1, 2, 0)
        admission.set_pressure(True)
        entered = asyncio.Event()

        async def batch():
            async with admission.slot(True):
                entered.set()

        queued = asyncio.create_task(batch())
        await asyncio.sleep(0)
        self.assertEqual(admission.stats()["queued"], 1)
        async with admission.slot(False):
            self.assertFalse(entered.is_set())
            admission.set_pressure(False)
            await asyncio.wait_for(entered.wait(), timeout=0.5)
        await queued
        self.assertEqual(admission.stats()["active"], 0)

    async def test_queue_is_bounded_and_wait_times_out(self):
        admission = Admission("adaptive", 1, 1, 0.05, 2, 0)
        admission.set_pressure(True)

        async def batch():
            async with admission.slot(True):
                self.fail("batch entered while pressure was active")

        queued = asyncio.create_task(batch())
        await asyncio.sleep(0)
        with self.assertRaises(QueueFull):
            await batch()
        with self.assertRaises(QueueExpired):
            await queued
        self.assertEqual(admission.stats()["queued"], 0)
        self.assertEqual(admission.stats()["rejected"], 1)
        self.assertEqual(admission.stats()["expired"], 1)

    async def test_cancelled_queued_and_active_requests_release_capacity(self):
        admission = Admission("fixed", 1, 1, 1, 2, 0)
        entered = asyncio.Event()

        async def request():
            async with admission.slot(False):
                entered.set()
                await asyncio.Future()

        active = asyncio.create_task(request())
        await entered.wait()
        queued = asyncio.create_task(request())
        await asyncio.sleep(0)
        for task in (queued, active):
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task
        async with admission.slot(False):
            self.assertEqual(admission.active, 1)
            self.assertFalse(admission.queue)

    async def test_fifo_priority_and_batch_aging(self):
        for mode, batch_age, expected in (
            ("fixed", 2, ["batch", "interactive"]),
            ("priority", 2, ["interactive", "batch"]),
            ("priority", 0, ["batch", "interactive"]),
        ):
            with self.subTest(mode=mode, batch_age=batch_age):
                admission = Admission(mode, 1, 2, 1, batch_age, 0)
                order = []

                async def request(traffic):
                    async with admission.slot(traffic == "batch"):
                        order.append(traffic)

                async with admission.slot(False):
                    batch = asyncio.create_task(request("batch"))
                    await asyncio.sleep(0)
                    interactive = asyncio.create_task(request("interactive"))
                    await asyncio.sleep(0)
                await asyncio.gather(batch, interactive)
                self.assertEqual(order, expected)


class PressureTests(unittest.TestCase):
    def test_thresholds_have_hysteresis_and_allow_partial_telemetry(self):
        def pressure(memory, psi, previous=False):
            return is_under_pressure(MemorySample(memory, psi), previous, 2048, 4096, 2, 0.5)

        self.assertTrue(pressure(2048, 0))
        self.assertTrue(pressure(8192, 2))
        self.assertTrue(pressure(3000, 0, True))
        self.assertTrue(pressure(8192, 1, True))
        self.assertFalse(pressure(4096, 0.5, True))
        self.assertFalse(pressure(8192, None, True))
        self.assertTrue(pressure(None, None, True))

    def test_reads_proc_and_handles_missing_psi(self):
        with tempfile.TemporaryDirectory() as root:
            proc = Path(root)
            (proc / "meminfo").write_text("MemAvailable: 4194304 kB\n")
            self.assertEqual(read_memory(proc), MemorySample(4096, None))
            (proc / "pressure").mkdir()
            (proc / "pressure/memory").write_text(
                "some avg10=2.40 avg60=0.17 avg300=0.03 total=123\n"
            )
            self.assertEqual(read_memory(proc), MemorySample(4096, 2.4))
