import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from amd_harness.profile import compare
from amd_harness.rocm import trace_phase


class ProfileTests(unittest.TestCase):
    def test_partial_sweep_cannot_choose_a_winner(self):
        row = {"n_prompt": 64, "n_gen": 0, "n_ubatch": 32, "avg_ts": 150,
               "stddev_ts": 1, "samples_ns": [1000]}
        with self.assertRaisesRegex(ValueError, "missing microbatch"):
            compare([row], {(64, 0)}, [32, 64])

    def test_trace_rollup_and_preserved_arguments(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp) / "prefill"

            def emit(command, **kwargs):
                self.assertEqual(command[command.index("--") + 1:], ["bench", "-p", "512", "-n", "0"])
                nested = directory / "host"
                nested.mkdir()
                (nested / "1_kernel_trace.csv").write_text(
                    'Kernel_Name,Start_Timestamp,End_Timestamp\n"mul<float, int>",5,15\n'
                    '"mul<float, int>",10,30\nadd,1,5\n'
                )
                (nested / "1_memory_copy_trace.csv").write_text(
                    "Direction,Start_Timestamp,End_Timestamp\nHOST_TO_DEVICE,5,20\n"
                )
                return subprocess.CompletedProcess(command, 0)

            with patch("amd_harness.rocm.subprocess.run", side_effect=emit):
                result = trace_phase(directory, "rocprofv3", ["bench", "-p", "512", "-n", "0"])
            self.assertEqual(result["kernels"][0],
                             {"name": "mul<float, int>", "calls": 2, "total_ns": 30})
            self.assertEqual(result["memory_copies"][0]["total_ns"], 15)

    def test_success_without_gpu_events_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            with patch("amd_harness.rocm.subprocess.run") as run:
                run.return_value.returncode = 0
                with self.assertRaisesRegex(ValueError, "no HIP kernel dispatch"):
                    trace_phase(Path(tmp) / "decode", "rocprofv3", ["bench"])
