import json
import tempfile
import unittest
from pathlib import Path

from compact.android import (
    LLAMA_CPP_COMMIT,
    LLAMA_CPP_TAG,
    atomic_write_json,
    build_llama_bench_command,
    build_llama_cli_command,
    build_remote_execution,
    detect_fallback_warnings,
    memory_accounting,
    package_accounting,
    parse_llama_bench_json,
    parse_llama_cli_timings,
    parse_meminfo,
    parse_proc_status,
    parse_thermal_zones,
    summarize_llama_bench,
)


class AndroidCommandTests(unittest.TestCase):
    def test_llama_bench_command_preserves_fixed_workload(self):
        command = build_llama_bench_command(
            "/data/local/tmp/llama-bench", "/data/local/tmp/model.gguf",
            prefill=512, decode=128, repetitions=5, threads=4,
        )
        self.assertEqual(
            command,
            [
                "/data/local/tmp/llama-bench", "-m", "/data/local/tmp/model.gguf",
                "-p", "512", "-n", "128", "-r", "5", "-o", "json",
                "-ngl", "0", "-t", "4",
            ],
        )
        self.assertNotIn("-c", command)

    def test_llama_cli_command_is_a_separate_context_run(self):
        command = build_llama_cli_command(
            "llama-cli", "model.gguf", context=8192, prompt="Hello", one_token=True,
        )
        self.assertEqual(command[command.index("-c") + 1], "8192")
        self.assertEqual(command[command.index("-n") + 1], "1")
        self.assertIn("--single-turn", command)
        self.assertIn("--no-warmup", command)
        self.assertIn("--perf", command)

    def test_remote_wrapper_has_pid_outputs_and_exit_sentinel(self):
        script = build_remote_execution(
            ["/tmp/llama-bench", "-m", "/tmp/a model.gguf"],
            run_dir="/data/local/tmp/run one", library_path="/data/local/tmp/lib",
        )
        self.assertIn("/pid", script)
        self.assertIn("/stdout.log", script)
        self.assertIn("/stderr.log", script)
        self.assertIn("/exit-status", script)
        self.assertIn("LD_LIBRARY_PATH=/data/local/tmp/lib", script)
        self.assertIn("'/tmp/a model.gguf'", script)
        self.assertIn("exit \"$status\"", script)

    def test_invalid_workload_is_rejected(self):
        with self.assertRaises(ValueError):
            build_llama_bench_command("bench", "model", prefill=0)
        with self.assertRaises(ValueError):
            build_llama_cli_command("cli", "model", context=0)


class AndroidParsingTests(unittest.TestCase):
    def test_llama_bench_json_and_phase_summary(self):
        rows = [
            {
                "model_size": 123456, "n_params": 1000000, "backend": "CPU",
                "n_prompt": 512, "n_gen": 0, "avg_ns": 1000000000,
                "avg_ts": 512.0, "stddev_ts": 2.0,
            },
            {
                "model_size": 123456, "n_params": 1000000, "backend": "CPU",
                "n_prompt": 0, "n_gen": 128, "avg_ns": 8000000000,
                "avg_ts": 16.0, "stddev_ts": 0.5,
            },
        ]
        parsed = parse_llama_bench_json(json.dumps(rows))
        summary = summarize_llama_bench(parsed)
        self.assertEqual(summary["model_size_bytes"], 123456)
        self.assertEqual(summary["n_params"], 1000000)
        self.assertEqual(summary["backend"], "CPU")
        self.assertEqual([test["phase"] for test in summary["tests"]], ["pp", "tg"])
        self.assertEqual(summary["tests"][1]["tokens_per_second"], 16.0)
        self.assertIn("excluded", summary["timing_scope"])

    def test_bad_llama_bench_json_is_not_silently_accepted(self):
        for value in ("not json", "{}", "[]", "[1]"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                parse_llama_bench_json(value)

    def test_proc_status_rss_and_hwm_are_bytes(self):
        status = "Name:\tllama-bench\nVmRSS:\t  1234 kB\nVmHWM:\t  2345 kB\n"
        self.assertEqual(
            parse_proc_status(status),
            {"vm_rss_bytes": 1234 * 1024, "vm_hwm_bytes": 2345 * 1024},
        )
        self.assertEqual(
            parse_proc_status("Name:\tllama-bench\n"),
            {"vm_rss_bytes": None, "vm_hwm_bytes": None},
        )

    def test_meminfo_and_thermal_parsing(self):
        self.assertEqual(parse_meminfo("MemTotal: 3900000 kB\n"), 3900000 * 1024)
        readings = parse_thermal_zones(
            "/sys/class/thermal/thermal_zone0|soc|45123\n"
            "bad line\n/sys/class/thermal/thermal_zone1|gpu|not-a-number\n"
        )
        self.assertEqual(readings, [{
            "zone": "/sys/class/thermal/thermal_zone0", "type": "soc",
            "millicelsius": 45123, "celsius": 45.123,
        }])

    def test_cli_internal_timing_never_becomes_ttft(self):
        text = (
            "llama_perf_context_print: prompt eval time = 250.50 ms / 4 tokens\n"
            "llama_perf_context_print:        eval time = 20.00 ms / 1 runs\n"
        )
        timing = parse_llama_cli_timings(text)
        self.assertEqual(timing["status"], "measured_internal_llama_perf_not_wall_ttft")
        self.assertAlmostEqual(timing["prompt_eval_seconds"], 0.2505)
        self.assertAlmostEqual(timing["first_eval_seconds"], 0.02)
        self.assertIsNone(timing["ttft_seconds"])
        self.assertEqual(parse_llama_cli_timings("no timings")["status"], "unmeasured_unparseable")


class AndroidSafetyAndAccountingTests(unittest.TestCase):
    def test_fallback_detection_covers_upstream_warnings(self):
        warnings = [
            "warning: blk.0.ffn_down.weight - ncols 100 not divisible by 256 (required for type TQ1_0)",
            "-> falling back to Q4_0",
            "(WARNING: must use F16 due to unusual shape)",
            "llama_model_quantize_impl: WARNING: 2 of 20 tensor(s) required fallback quantization",
        ]
        self.assertEqual(detect_fallback_warnings("\n".join(warnings)), warnings)
        self.assertEqual(detect_fallback_warnings("model quantized to TQ2_0 successfully"), [])

    def test_memory_accounting_does_not_add_package_to_rss(self):
        samples = [
            {"vm_rss_bytes": 1000, "vm_hwm_bytes": 1200},
            {"vm_rss_bytes": 1800, "vm_hwm_bytes": 2000},
        ]
        result = memory_accounting(samples, package_bytes=1500, device_ram_bytes=10000)
        self.assertEqual(result["peak_sampled_rss_bytes"], 1800)
        self.assertEqual(result["peak_rss_bytes"], 2000)
        self.assertEqual(result["package_bytes"], 1500)
        self.assertNotIn("package_plus_peak_rss_bytes", result)
        self.assertAlmostEqual(result["peak_rss_ram_fraction"], 0.2)

    def test_empty_memory_is_unmeasured(self):
        result = memory_accounting([], package_bytes=1500)
        self.assertEqual(result["status"], "unmeasured")
        self.assertIsNone(result["peak_rss_bytes"])

    def test_package_verification_and_mismatch(self):
        verified = package_accounting(
            local_bytes=100, local_sha256="a" * 64, remote_bytes=100, remote_sha256="a" * 64,
        )
        self.assertTrue(verified["verified"])
        self.assertEqual(verified["verification"], "size_and_sha256")
        mismatch = package_accounting(
            local_bytes=100, local_sha256="a" * 64, remote_bytes=101, remote_sha256="a" * 64,
        )
        self.assertFalse(mismatch["verified"])
        size_only = package_accounting(
            local_bytes=100, local_sha256="a" * 64, remote_bytes=100, remote_sha256=None,
        )
        self.assertTrue(size_only["verified"])
        self.assertIsNone(size_only["sha256_match"])

    def test_manifest_write_is_atomic_and_never_replaces(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "manifest.json"
            atomic_write_json(path, {"status": "complete"})
            self.assertEqual(json.loads(path.read_text(encoding="utf-8")), {"status": "complete"})
            with self.assertRaises(FileExistsError):
                atomic_write_json(path, {"status": "overwritten"})
            self.assertEqual(json.loads(path.read_text(encoding="utf-8")), {"status": "complete"})
            self.assertEqual(list(Path(directory).glob("*.tmp")), [])

    def test_pin_is_full_commit(self):
        self.assertEqual(LLAMA_CPP_TAG, "b10829")
        self.assertRegex(LLAMA_CPP_COMMIT, r"^[0-9a-f]{40}$")


if __name__ == "__main__":
    unittest.main()
