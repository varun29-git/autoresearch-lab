"""Offline-testable adb orchestration for pinned llama.cpp Android benchmarks."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shlex
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

LLAMA_CPP_TAG = "b10829"
LLAMA_CPP_COMMIT = "5fdfa6282936576d2f352d4b97f397a109f207a6"
DEFAULT_CONTEXTS = (512, 4096, 8192)

_FALLBACK_PATTERNS = tuple(
    re.compile(pattern, re.IGNORECASE)
    for pattern in (
        r"required\s+fallback\s+quantization",
        r"falling\s+back\s+to\s+(?:q4_0|f16|f32)",
        r"must\s+use\s+f16\s+due\s+to\s+unusual\s+shape",
        r"not\s+divisible\s+by\s+\d+\s*\(required\s+for\s+type",
    )
)


class AdbError(RuntimeError):
    """An adb command, device check, or remote benchmark failed."""


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_write_json(path: str | Path, value: object) -> None:
    """Publish a JSON manifest atomically without replacing an existing file."""
    destination = Path(path)
    if destination.exists():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary_name = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=destination.parent,
            prefix=destination.name + ".", suffix=".tmp", delete=False,
        ) as handle:
            temporary_name = handle.name
            json.dump(value, handle, indent=2, ensure_ascii=False, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.link(temporary_name, destination)
        os.unlink(temporary_name)
        temporary_name = None
    finally:
        if temporary_name is not None:
            try:
                os.unlink(temporary_name)
            except FileNotFoundError:
                pass


def build_llama_bench_command(
    binary: str,
    model: str,
    *,
    prefill: int = 512,
    decode: int = 128,
    repetitions: int = 3,
    threads: int | None = None,
) -> list[str]:
    """Build the pinned benchmark command; b10829 llama-bench has no -c flag."""
    if prefill < 1 or decode < 1 or repetitions < 1:
        raise ValueError("prefill, decode, and repetitions must be positive")
    command = [
        binary, "-m", model, "-p", str(prefill), "-n", str(decode),
        "-r", str(repetitions), "-o", "json", "-ngl", "0",
    ]
    if threads is not None:
        if threads < 1:
            raise ValueError("threads must be positive")
        command.extend(("-t", str(threads)))
    return command


def build_llama_cli_command(
    binary: str,
    model: str,
    *,
    context: int,
    prompt: str = "Hello",
    one_token: bool = False,
    threads: int | None = None,
) -> list[str]:
    """Build a noninteractive context run, optionally generating one token."""
    if context < 1:
        raise ValueError("context must be positive")
    command = [
        binary, "-m", model, "-c", str(context), "-p", prompt,
        "-n", "1" if one_token else "0", "--single-turn", "--no-warmup",
        "--perf", "-ngl", "0",
    ]
    if threads is not None:
        if threads < 1:
            raise ValueError("threads must be positive")
        command.extend(("-t", str(threads)))
    return command


def build_remote_execution(
    command: list[str],
    *,
    run_dir: str,
    library_path: str | None = None,
) -> str:
    """Wrap a remote command with PID, output, and explicit exit-status files."""
    pid_path = run_dir + "/pid"
    stdout_path = run_dir + "/stdout.log"
    stderr_path = run_dir + "/stderr.log"
    exit_path = run_dir + "/exit-status"
    environment = "env"
    if library_path:
        environment += " LD_LIBRARY_PATH=" + shlex.quote(library_path)
    return (
        f"mkdir -p {shlex.quote(run_dir)} || exit $?; "
        f"( printf '%s\\n' \"$$\" > {shlex.quote(pid_path)}; "
        f"exec {environment} {shlex.join(command)} ) "
        f"> {shlex.quote(stdout_path)} 2> {shlex.quote(stderr_path)}; "
        "status=$?; "
        f"printf '%s\\n' \"$status\" > {shlex.quote(exit_path)}; "
        "exit \"$status\""
    )


def parse_llama_bench_json(text: str) -> list[dict]:
    """Parse a JSON array, rejecting malformed or non-object benchmark rows."""
    try:
        value = json.loads(text)
    except json.JSONDecodeError as error:
        raise ValueError(f"llama-bench stdout is not one JSON document: {error}") from error
    if not isinstance(value, list) or not value:
        raise ValueError("llama-bench JSON must be a nonempty array")
    if any(not isinstance(row, dict) for row in value):
        raise ValueError("llama-bench JSON rows must be objects")
    return value


def summarize_llama_bench(rows: list[dict]) -> dict:
    """Retain upstream fields and derive explicit pp/tg rates in tokens/second."""
    tests = []
    for row in rows:
        if "avg_ns" not in row or "avg_ts" not in row:
            raise ValueError("llama-bench row lacks avg_ns or avg_ts")
        n_prompt = int(row.get("n_prompt", 0))
        n_gen = int(row.get("n_gen", 0))
        if n_prompt > 0 and n_gen == 0:
            phase = "pp"
        elif n_gen > 0 and n_prompt == 0:
            phase = "tg"
        else:
            phase = "pp+tg"
        tests.append({
            "phase": phase,
            "n_prompt": n_prompt,
            "n_gen": n_gen,
            "avg_ns": float(row["avg_ns"]),
            "tokens_per_second": float(row["avg_ts"]),
            "stddev_tokens_per_second": float(row["stddev_ts"]) if "stddev_ts" in row else None,
        })
    first = rows[0]
    return {
        "model_size_bytes": int(first["model_size"]) if "model_size" in first else None,
        "n_params": int(first["n_params"]) if "n_params" in first else None,
        "backend": first.get("backend"),
        "tests": tests,
        "timing_scope": "llama-bench only; tokenization and sampling are excluded",
    }


def _parse_kibibytes(value: str, unit: str) -> int:
    if unit.lower() != "kb":
        raise ValueError(f"expected kB, got {unit!r}")
    return int(value) * 1024


def parse_proc_status(text: str) -> dict[str, int | None]:
    """Read Linux VmRSS/VmHWM in bytes; absent fields remain unmeasured."""
    values: dict[str, int | None] = {"vm_rss_bytes": None, "vm_hwm_bytes": None}
    names = {"VmRSS": "vm_rss_bytes", "VmHWM": "vm_hwm_bytes"}
    for line in text.splitlines():
        match = re.match(r"^(VmRSS|VmHWM):\s+(\d+)\s+(\S+)\s*$", line)
        if match:
            values[names[match.group(1)]] = _parse_kibibytes(match.group(2), match.group(3))
    return values


def parse_meminfo(text: str) -> int | None:
    match = re.search(r"^MemTotal:\s+(\d+)\s+(\S+)\s*$", text, re.MULTILINE)
    return _parse_kibibytes(match.group(1), match.group(2)) if match else None


def parse_thermal_zones(text: str) -> list[dict]:
    readings = []
    for line in text.splitlines():
        fields = line.strip().split("|", 2)
        if len(fields) != 3:
            continue
        zone, zone_type, raw_temperature = fields
        try:
            millicelsius = int(raw_temperature)
        except ValueError:
            continue
        readings.append({
            "zone": zone,
            "type": zone_type,
            "millicelsius": millicelsius,
            "celsius": millicelsius / 1000.0,
        })
    return readings


def detect_fallback_warnings(text: str) -> list[str]:
    """Return upstream quantization fallback warnings that must fail conversion."""
    return [
        line.strip() for line in text.splitlines()
        if any(pattern.search(line) for pattern in _FALLBACK_PATTERNS)
    ]


def memory_accounting(
    samples: list[dict],
    *,
    package_bytes: int,
    device_ram_bytes: int | None = None,
) -> dict:
    """Keep package storage and RSS separate because mapped weights may occupy both."""
    rss_values = [int(sample["vm_rss_bytes"]) for sample in samples if sample.get("vm_rss_bytes") is not None]
    hwm_values = [int(sample["vm_hwm_bytes"]) for sample in samples if sample.get("vm_hwm_bytes") is not None]
    sampled_peak = max(rss_values) if rss_values else None
    peak = max(hwm_values) if hwm_values else sampled_peak
    return {
        "status": "measured" if peak is not None else "unmeasured",
        "sample_count": len(samples),
        "package_bytes": int(package_bytes),
        "peak_sampled_rss_bytes": sampled_peak,
        "peak_rss_bytes": peak,
        "device_ram_bytes": device_ram_bytes,
        "peak_rss_ram_fraction": peak / device_ram_bytes if peak is not None and device_ram_bytes else None,
        "accounting_note": (
            "Package bytes are not added to RSS: file-backed model mappings can already be included in RSS. "
            "VmHWM is process peak, not total-device or KV-only memory."
        ),
    }


def package_accounting(
    *,
    local_bytes: int,
    local_sha256: str,
    remote_bytes: int,
    remote_sha256: str | None,
) -> dict:
    size_match = local_bytes == remote_bytes
    hash_match = local_sha256 == remote_sha256 if remote_sha256 is not None else None
    return {
        "local_bytes": int(local_bytes),
        "remote_bytes": int(remote_bytes),
        "local_sha256": local_sha256,
        "remote_sha256": remote_sha256,
        "size_match": size_match,
        "sha256_match": hash_match,
        "verification": "size_and_sha256" if remote_sha256 is not None else "size_only",
        "verified": size_match and hash_match is not False,
    }


def parse_llama_cli_timings(text: str) -> dict:
    """Parse llama-perf internals without presenting them as wall-clock TTFT."""
    patterns = {
        "prompt_eval_seconds": r"prompt eval time\s*=\s*([0-9.]+)\s*(ms|s)\s*/\s*(\d+)",
        "first_eval_seconds": r"(?<!prompt )eval time\s*=\s*([0-9.]+)\s*(ms|s)\s*/\s*(\d+)",
    }
    result = {
        "status": "unmeasured_unparseable",
        "prompt_eval_seconds": None,
        "first_eval_seconds": None,
        "ttft_seconds": None,
        "ttft_status": "unmeasured",
    }
    for name, pattern in patterns.items():
        match = re.search(pattern, text)
        if match is None or int(match.group(3)) < 1:
            return result
        seconds = float(match.group(1)) / (1000.0 if match.group(2) == "ms" else 1.0)
        result[name] = seconds
    result["status"] = "measured_internal_llama_perf_not_wall_ttft"
    return result


@dataclass
class AdbResult:
    stdout: str
    stderr: str
    returncode: int


class AdbClient:
    def __init__(self, adb: str = "adb", serial: str | None = None):
        self.adb = adb
        self.serial = serial
        self.base = [adb] + (["-s", serial] if serial else [])

    def run(self, arguments: list[str], *, check: bool = True, timeout: int = 60) -> AdbResult:
        try:
            completed = subprocess.run(
                self.base + arguments, text=True, capture_output=True,
                timeout=timeout, check=False,
            )
        except FileNotFoundError as error:
            raise AdbError(f"adb executable not found: {self.adb}") from error
        except subprocess.TimeoutExpired as error:
            raise AdbError(f"adb command timed out: {arguments}") from error
        result = AdbResult(completed.stdout, completed.stderr, completed.returncode)
        if check and result.returncode != 0:
            raise AdbError(
                f"adb command failed ({result.returncode}): {arguments}\n"
                f"{result.stderr}{result.stdout}"
            )
        return result

    def check_device(self) -> str:
        if shutil.which(self.adb) is None and not Path(self.adb).is_file():
            raise AdbError(f"adb executable not found: {self.adb}")
        state = self.run(["get-state"]).stdout.strip()
        if state != "device":
            raise AdbError(f"expected one authorized device in 'device' state, got {state!r}")
        self.run(["shell", "true"])
        return state

    def shell(self, command: str, *, check: bool = True, timeout: int = 60) -> AdbResult:
        return self.run(["shell", command], check=check, timeout=timeout)

    def popen_shell(self, command: str) -> subprocess.Popen:
        return subprocess.Popen(
            self.base + ["shell", command], text=True,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        )

    def push(self, local: Path, remote: str) -> None:
        self.run(["push", str(local), remote], timeout=600)

    def pull(self, remote: str, local: Path) -> None:
        self.run(["pull", remote, str(local)], timeout=120)

    def remote_size(self, path: str) -> int:
        result = self.shell(f"wc -c < {shlex.quote(path)}")
        return int(result.stdout.strip())

    def remote_sha256(self, path: str) -> str | None:
        result = self.shell(f"sha256sum {shlex.quote(path)}", check=False)
        candidate = result.stdout.split()[0] if result.stdout.split() else ""
        if result.returncode == 0 and re.fullmatch(r"[0-9a-fA-F]{64}", candidate):
            return candidate.lower()
        return None


class AndroidBenchmark:
    def __init__(
        self,
        client: AdbClient,
        *,
        model: Path,
        llama_bench: Path,
        llama_cli: Path,
        output_dir: Path,
        remote_root: str = "/data/local/tmp/compact-intelligence",
        contexts: tuple[int, ...] = DEFAULT_CONTEXTS,
        prefill: int = 512,
        decode: int = 128,
        repetitions: int = 3,
        threads: int | None = None,
        poll_interval: float = 0.2,
        timeout_seconds: int = 3600,
        library_path: str | None = None,
        one_token: bool = False,
    ):
        if not contexts or any(context < 1 for context in contexts):
            raise ValueError("at least one positive context is required")
        if poll_interval <= 0 or timeout_seconds <= 0:
            raise ValueError("poll interval and timeout must be positive")
        self.client = client
        self.model = model
        self.llama_bench = llama_bench
        self.llama_cli = llama_cli
        self.output_dir = output_dir
        self.contexts = contexts
        self.prefill = prefill
        self.decode = decode
        self.repetitions = repetitions
        self.threads = threads
        self.poll_interval = poll_interval
        self.timeout_seconds = timeout_seconds
        self.library_path = library_path
        self.one_token = one_token
        self.run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + f"-{os.getpid()}"
        self.remote_run_dir = remote_root.rstrip("/") + "/" + self.run_id

    def _device_info(self) -> dict:
        properties = {}
        for key, name in (
            ("model", "ro.product.model"),
            ("abi", "ro.product.cpu.abi"),
            ("build_fingerprint", "ro.build.fingerprint"),
            ("android_sdk", "ro.build.version.sdk"),
            ("soc", "ro.soc.model"),
            ("hardware", "ro.hardware"),
        ):
            properties[key] = self.client.shell(f"getprop {name}").stdout.strip() or None
        if not properties["soc"]:
            properties["soc"] = self.client.shell("getprop ro.hardware.chipname").stdout.strip() or None
        meminfo = self.client.shell("cat /proc/meminfo").stdout
        properties["ram_bytes"] = parse_meminfo(meminfo)
        properties["serial"] = self.client.serial
        return properties

    def _thermal_readings(self) -> list[dict]:
        command = (
            "for zone in /sys/class/thermal/thermal_zone*; do "
            "if [ -r \"$zone/temp\" ] && [ -r \"$zone/type\" ]; then "
            "printf '%s|%s|%s\\n' \"$zone\" \"$(cat \"$zone/type\")\" \"$(cat \"$zone/temp\")\"; "
            "fi; done"
        )
        result = self.client.shell(command, check=False)
        return parse_thermal_zones(result.stdout) if result.returncode == 0 else []

    def _push_artifacts(self) -> tuple[dict, str, str]:
        self.client.shell(f"mkdir -p {shlex.quote(self.remote_run_dir)}")
        remote_model = self.remote_run_dir + "/model.gguf"
        remote_bench = self.remote_run_dir + "/llama-bench"
        remote_cli = self.remote_run_dir + "/llama-cli"
        for local, remote in (
            (self.model, remote_model), (self.llama_bench, remote_bench), (self.llama_cli, remote_cli)
        ):
            if not local.is_file():
                raise FileNotFoundError(local)
            self.client.push(local, remote)
        self.client.shell(f"chmod 700 {shlex.quote(remote_bench)} {shlex.quote(remote_cli)}")
        package = package_accounting(
            local_bytes=self.model.stat().st_size,
            local_sha256=sha256_file(self.model),
            remote_bytes=self.client.remote_size(remote_model),
            remote_sha256=self.client.remote_sha256(remote_model),
        )
        if not package["verified"]:
            raise AdbError(f"remote model package verification failed: {package}")
        package.update({
            "local_path": str(self.model),
            "remote_path": remote_model,
            "local_mib": package["local_bytes"] / (1024 * 1024),
        })
        return package, remote_bench, remote_cli

    def _read_pid(self, run_dir: str) -> int | None:
        result = self.client.shell(f"cat {shlex.quote(run_dir + '/pid')}", check=False)
        candidate = result.stdout.strip()
        return int(candidate) if result.returncode == 0 and candidate.isdigit() else None

    def _execute_remote(self, name: str, command: list[str]) -> dict:
        remote_dir = self.remote_run_dir + "/" + name
        local_dir = self.output_dir / name
        local_dir.mkdir()
        script = build_remote_execution(command, run_dir=remote_dir, library_path=self.library_path)
        process = self.client.popen_shell(script)
        samples = []
        thermal_samples = []
        pid = None
        started = time.monotonic()
        timed_out = False
        try:
            while process.poll() is None:
                if pid is None:
                    pid = self._read_pid(remote_dir)
                if pid is not None:
                    status = self.client.shell(f"cat /proc/{pid}/status", check=False)
                    if status.returncode == 0:
                        sample = {"elapsed_seconds": time.monotonic() - started}
                        sample.update(parse_proc_status(status.stdout))
                        if sample["vm_rss_bytes"] is not None or sample["vm_hwm_bytes"] is not None:
                            samples.append(sample)
                    thermal_samples.append({
                        "elapsed_seconds": time.monotonic() - started,
                        "readings": self._thermal_readings(),
                    })
                if time.monotonic() - started > self.timeout_seconds:
                    timed_out = True
                    if pid is not None:
                        self.client.shell(f"kill {pid}", check=False)
                    process.terminate()
                    break
                time.sleep(self.poll_interval)
            adapter_stdout, adapter_stderr = process.communicate(timeout=30)
        finally:
            if process.poll() is None:
                process.terminate()
                process.wait(timeout=30)
        (local_dir / "adb-stdout.log").write_text(adapter_stdout or "", encoding="utf-8")
        (local_dir / "adb-stderr.log").write_text(adapter_stderr or "", encoding="utf-8")
        for remote_name, local_name in (
            ("stdout.log", "stdout.log"), ("stderr.log", "stderr.log"), ("exit-status", "exit-status.txt")
        ):
            self.client.pull(remote_dir + "/" + remote_name, local_dir / local_name)
        exit_text = (local_dir / "exit-status.txt").read_text(encoding="utf-8").strip()
        try:
            remote_returncode = int(exit_text)
        except ValueError as error:
            raise AdbError(f"invalid remote exit sentinel for {name}: {exit_text!r}") from error
        result = {
            "command": command,
            "remote_command": script,
            "pid": pid,
            "adb_returncode": process.returncode,
            "remote_returncode": remote_returncode,
            "wall_seconds": time.monotonic() - started,
            "memory_samples": samples,
            "thermal_samples": thermal_samples,
            "artifacts": {
                "stdout": str(local_dir / "stdout.log"),
                "stderr": str(local_dir / "stderr.log"),
                "adb_stdout": str(local_dir / "adb-stdout.log"),
                "adb_stderr": str(local_dir / "adb-stderr.log"),
            },
        }
        if timed_out:
            raise AdbError(f"remote run timed out: {name}")
        if process.returncode != 0 or remote_returncode != 0:
            raise AdbError(
                f"remote run failed: {name}; adb={process.returncode}, remote={remote_returncode}; "
                f"see {local_dir}"
            )
        return result

    def run(self) -> dict:
        self.output_dir.mkdir(parents=True, exist_ok=False)
        started = datetime.now(timezone.utc).isoformat()
        manifest = {
            "schema_version": 1,
            "status": "running",
            "started_utc": started,
            "run_id": self.run_id,
            "llama_cpp": {"tag": LLAMA_CPP_TAG, "commit": LLAMA_CPP_COMMIT},
            "configuration": {
                "contexts": list(self.contexts),
                "prefill_tokens": self.prefill,
                "decode_tokens": self.decode,
                "repetitions": self.repetitions,
                "threads": self.threads,
                "one_token": self.one_token,
            },
            "kv_context_method": {
                "status": "separate_llama_cli_runs",
                "note": (
                    "Pinned llama-bench has no -c option and allocates n_prompt+n_gen tokens. "
                    "Requested contexts apply only to separate llama-cli runs; RSS deltas are not KV-only bytes."
                ),
                "llama_bench_context_tokens": self.prefill + self.decode,
            },
            "ttft": {
                "status": "unmeasured",
                "seconds": None,
                "reason": "llama-perf internals and process wall time are not end-to-end first-token wall latency",
            },
            "energy": {
                "status": "unmeasured",
                "joules": None,
                "reason": "No validated power monitor is configured; battery percentage is not used",
            },
            "runs": [],
        }
        try:
            self.client.check_device()
            manifest["device"] = self._device_info()
            package, remote_bench, remote_cli = self._push_artifacts()
            manifest["model_package"] = package
            manifest["remote_binaries"] = {"llama_bench": remote_bench, "llama_cli": remote_cli}
            previous_context_peak = None
            for context in self.contexts:
                bench_command = build_llama_bench_command(
                    remote_bench, str(package["remote_path"]), prefill=self.prefill,
                    decode=self.decode, repetitions=self.repetitions, threads=self.threads,
                )
                bench = self._execute_remote(f"context-{context}-llama-bench", bench_command)
                bench_stdout = Path(bench["artifacts"]["stdout"]).read_text(encoding="utf-8")
                bench_stderr = Path(bench["artifacts"]["stderr"]).read_text(encoding="utf-8")
                fallback_warnings = detect_fallback_warnings(bench_stdout + "\n" + bench_stderr)
                if fallback_warnings:
                    raise AdbError(f"quantization fallback warnings on device: {fallback_warnings}")
                bench_rows = parse_llama_bench_json(bench_stdout)
                bench["benchmark"] = summarize_llama_bench(bench_rows)
                bench["memory"] = memory_accounting(
                    bench.pop("memory_samples"), package_bytes=package["local_bytes"],
                    device_ram_bytes=manifest["device"]["ram_bytes"],
                )
                bench["requested_context_metadata_only"] = context

                cli_command = build_llama_cli_command(
                    remote_cli, str(package["remote_path"]), context=context,
                    prompt="Hello", one_token=self.one_token, threads=self.threads,
                )
                context_run = self._execute_remote(f"context-{context}-llama-cli", cli_command)
                cli_stdout = Path(context_run["artifacts"]["stdout"]).read_text(encoding="utf-8")
                cli_stderr = Path(context_run["artifacts"]["stderr"]).read_text(encoding="utf-8")
                context_run["timing"] = (
                    parse_llama_cli_timings(cli_stdout + "\n" + cli_stderr)
                    if self.one_token else {"status": "not_requested", "ttft_seconds": None}
                )
                context_run["memory"] = memory_accounting(
                    context_run.pop("memory_samples"), package_bytes=package["local_bytes"],
                    device_ram_bytes=manifest["device"]["ram_bytes"],
                )
                context_run["requested_context_tokens"] = context
                peak = context_run["memory"]["peak_rss_bytes"]
                context_run["peak_rss_delta_from_previous_context_bytes"] = (
                    peak - previous_context_peak if peak is not None and previous_context_peak is not None else None
                )
                previous_context_peak = peak if peak is not None else previous_context_peak
                manifest["runs"].append({
                    "requested_context_tokens": context,
                    "llama_bench": bench,
                    "kv_context_probe": context_run,
                })
            manifest["status"] = "complete"
            manifest["finished_utc"] = datetime.now(timezone.utc).isoformat()
        except Exception as error:
            manifest["status"] = "failed"
            manifest["finished_utc"] = datetime.now(timezone.utc).isoformat()
            manifest["error"] = {"type": type(error).__name__, "message": str(error)}
            atomic_write_json(self.output_dir / "manifest.json", manifest)
            raise
        atomic_write_json(self.output_dir / "manifest.json", manifest)
        return manifest
