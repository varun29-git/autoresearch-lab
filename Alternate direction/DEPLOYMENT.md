# Compact Intelligence: llama.cpp ternary conversion and Android execution

## Evidence status

This is execution tooling, not a device result. The host used for development has no `adb`; no Android benchmark, GGUF conversion, model download, GPU job, or cloud job was run. Only offline Python tests and shell syntax checks apply. A 4 GB Android claim requires the measurements in [Acceptance on an actual 4 GB device](#acceptance-on-an-actual-4-gb-device).

The entire flow pins **llama.cpp b10829**, commit **`5fdfa6282936576d2f352d4b97f397a109f207a6`**. Use existing local source checkouts, builds, models, calibration text, and output directories. Keep GGUFs, imatrix files, calibration data, and benchmark results outside Git.

## 1. Model conversion routes

Produce a local **BF16 GGUF** before using the ternary conversion script:

| Model | Required GGUF construction route |
|---|---|
| Qwen3 | Pinned llama.cpp common `convert_hf_to_gguf.py` path |
| Spark2_5 | Custom `conversion/spark2_5.py`, including fused QKV, head gates, and hybrid RoPE handling |
| Llama / MiniCPM5 | Standard pinned llama.cpp common converter |

For an existing local Hugging Face Qwen3 or Llama/MiniCPM5 export, the common route is:

```bash
export LLAMA_CPP=/absolute/path/to/llama.cpp
export ARTIFACTS=/absolute/path/outside/repo/compact-artifacts
mkdir -p "$ARTIFACTS"
python3 "$LLAMA_CPP/convert_hf_to_gguf.py" /absolute/path/to/existing-local-model \
  --outfile "$ARTIFACTS/model-bf16.gguf" --outtype bf16
```

For Spark2_5, use the same top-level converter. Its registry imports `conversion/spark2_5.py`, which supplies the model-specific fused-QKV/head-gate/hybrid-RoPE implementation; that module is not a standalone CLI:

```bash
python3 "$LLAMA_CPP/convert_hf_to_gguf.py" /absolute/path/to/existing-local-spark-model \
  --outfile "$ARTIFACTS/model-bf16.gguf" --outtype bf16
```

The deployment tooling starts only after a BF16 GGUF exists. It does not download a model or modify a translation pipeline.

## 2. Reproducible builds

Check the pin before building. The conversion script checks it again and refuses any other revision.

```bash
git -C "$LLAMA_CPP" rev-parse HEAD
# Required: 5fdfa6282936576d2f352d4b97f397a109f207a6
```

### Host quantization tools

```bash
export HOST_BUILD=/absolute/path/to/llama-build-host-b10829
cmake -S "$LLAMA_CPP" -B "$HOST_BUILD" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DGGML_OPENMP=OFF -DGGML_LLAMAFILE=OFF \
  -DLLAMA_OPENSSL=OFF
cmake --build "$HOST_BUILD" --target llama-quantize llama-imatrix -j
```

### Android arm64 tools

Use an existing Android NDK. `android-28`, `arm64-v8a`, and the disabled features below are intentional. `GGML_NATIVE=OFF` avoids building for the host CPU rather than the device.

```bash
export ANDROID_NDK=/absolute/path/to/android-ndk
export ANDROID_BUILD=/absolute/path/to/llama-build-android-b10829
cmake -S "$LLAMA_CPP" -B "$ANDROID_BUILD" -G Ninja \
  -DCMAKE_TOOLCHAIN_FILE="$ANDROID_NDK/build/cmake/android.toolchain.cmake" \
  -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=android-28 \
  -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=OFF -DGGML_OPENMP=OFF \
  -DGGML_LLAMAFILE=OFF -DLLAMA_OPENSSL=OFF
cmake --build "$ANDROID_BUILD" --target llama-bench llama-cli -j
```

The runner uses `$ANDROID_BUILD/bin/llama-bench` and `$ANDROID_BUILD/bin/llama-cli`. Upstream also provides `examples/llama.android` for an application integration; this command-line workflow does not claim to build or benchmark that APK.

## 3. TQ1_0 / TQ2_0 conversion

`Alternate direction/scripts/convert_to_ternary_gguf.sh` always passes `--pure`, writes to a temporary GGUF in the destination directory, scans all quantizer output for fallback warnings, and publishes only a clean result. It never requantizes an existing quantized GGUF and never overwrites the input, output, log, checksum, or byte-count sidecars.

```bash
export CONVERTER="/Users/varundaiya/CI-1/Alternate direction/scripts/convert_to_ternary_gguf.sh"

"$CONVERTER" --llama-cpp "$LLAMA_CPP" --build-dir "$HOST_BUILD" \
  --input "$ARTIFACTS/model-bf16.gguf" \
  --output "$ARTIFACTS/model-tq1_0-pure.gguf" --type TQ1_0 --threads 8

"$CONVERTER" --llama-cpp "$LLAMA_CPP" --build-dir "$HOST_BUILD" \
  --input "$ARTIFACTS/model-bf16.gguf" \
  --output "$ARTIFACTS/model-tq2_0-pure.gguf" --type TQ2_0 --threads 8
```

Each successful conversion produces:

- the new GGUF;
- `<output>.log`, containing the complete conversion log;
- `<output>.sha256`, containing SHA256 and the output basename;
- `<output>.bytes`, containing the actual decimal file size.

```bash
cat "$ARTIFACTS/model-tq1_0-pure.gguf.sha256"
cat "$ARTIFACTS/model-tq1_0-pure.gguf.bytes"
shasum -a 256 -c "$ARTIFACTS/model-tq1_0-pure.gguf.sha256"  # run in ARTIFACTS
```

### Dry-run inspection and fallback gate

Upstream `--dry-run` reports the proposed quantization/size without publishing a GGUF or sidecars:

```bash
"$CONVERTER" --llama-cpp "$LLAMA_CPP" --build-dir "$HOST_BUILD" \
  --input "$ARTIFACTS/model-bf16.gguf" \
  --output "$ARTIFACTS/model-tq2_0-inspected.gguf" --type TQ2_0 \
  --threads 8 --dry-run
```

Any upstream incompatible-shape warning, `falling back to Q4_0/F16/F32`, unusual-shape F16 warning, or final fallback summary is a **failure**, even when the quantizer exits zero. `--pure` disables default mixtures; it does **not** prevent incompatible-shape fallback. One-dimensional tensors remain high precision. Defaults without `--pure` can retain token embeddings as Q4_K and output as Q6_K, so an artifact named “ternary” must still be audited tensor by tensor.

### Calibrated imatrix variant

Generate an imatrix from an existing local, representative calibration text and the BF16 GGUF, then use a separate output path:

```bash
"$HOST_BUILD/bin/llama-imatrix" \
  -m "$ARTIFACTS/model-bf16.gguf" \
  -f /absolute/path/to/existing-calibration.txt \
  -o "$ARTIFACTS/model-calibration.imatrix" -c 512 -ngl 0

"$CONVERTER" --llama-cpp "$LLAMA_CPP" --build-dir "$HOST_BUILD" \
  --input "$ARTIFACTS/model-bf16.gguf" \
  --output "$ARTIFACTS/model-tq2_0-pure-imatrix.gguf" --type TQ2_0 \
  --imatrix "$ARTIFACTS/model-calibration.imatrix" --threads 8
```

Record calibration provenance and evaluate quality separately. The presence of an imatrix is not evidence of retained accuracy.

### Explicit mixed-precision exceptions

Create a tensor-type file outside Git. Names and types must match the pinned quantizer's expectations; inspect conversion output rather than assuming a match:

```text
token_embd.weight=Q4_K
output.weight=Q6_K
blk.0.ffn_down.weight=Q6_K
```

```bash
"$CONVERTER" --llama-cpp "$LLAMA_CPP" --build-dir "$HOST_BUILD" \
  --input "$ARTIFACTS/model-bf16.gguf" \
  --output "$ARTIFACTS/model-tq2_0-pure-exceptions.gguf" --type TQ2_0 \
  --tensor-type-file /absolute/path/to/ternary-exceptions.txt --threads 8
```

This remains an explicit `--pure` run with listed exceptions, not an implicit default mixture. Exceptions can improve quality but increase package size and can themselves encounter incompatible shapes.

### Analytical size estimates are not artifact sizes

For compatible quantized 2D weights only:

| Type | Bytes per 256 weights | Payload bits/weight |
|---|---:|---:|
| TQ1_0 | 54 | 1.6875 |
| TQ2_0 | 66 | 2.0625 |

An analytical payload estimate is `compatible_weight_count * bytes_per_block / 256`. It excludes GGUF metadata and alignment, high-precision 1D tensors, embeddings/output exceptions, and incompatible fallbacks. Use the `.bytes` sidecar and GGUF tensor inspection for the real package; never present the payload formula as the measured file size.

## 4. Android benchmark execution

Prerequisites:

1. Install `adb` and authorize exactly the intended device. Use `--serial` when more than one is attached.
2. Confirm free storage before pushing; each run creates a unique directory and does not delete earlier runs.
3. Use the pinned arm64 binaries and an existing converted GGUF.
4. Keep the device on a stable power/thermal setup. Do not reset `batterystats`.

```bash
python3 "/Users/varundaiya/CI-1/Alternate direction/scripts/android_bench.py" \
  --adb /absolute/path/to/adb --serial DEVICE_SERIAL \
  --model "$ARTIFACTS/model-tq2_0-pure.gguf" \
  --llama-bench "$ANDROID_BUILD/bin/llama-bench" \
  --llama-cli "$ANDROID_BUILD/bin/llama-cli" \
  --output-dir "$ARTIFACTS/android-tq2_0-run-001" \
  --contexts 512 4096 8192 --prefill 512 --decode 128 \
  --repetitions 3 --poll-interval 0.2
```

The output directory must be new. The runner:

- checks adb and device state, ABI, model, SoC/hardware, RAM, and build fingerprint;
- pushes to a unique remote run directory and verifies model bytes, plus SHA256 when device `sha256sum` is available;
- records package bytes/hash separately from process memory;
- saves raw llama-bench JSON, stdout, stderr, adb logs, and an explicit remote exit-status file;
- treats either a nonzero adb status or nonzero remote status as failure;
- polls `/proc/PID/status` for `VmRSS` and `VmHWM` while the remote process runs;
- samples readable `/sys/class/thermal/thermal_zone*` sensors before/during execution and records unavailable sensors as absent, not zero;
- writes `manifest.json` atomically on both success and failure, with no replacement of an existing manifest.

`llama-bench` reports model size, parameter count, backend, and pp/tg rates. Its timing excludes tokenization and sampling. RSS polling is sampled and can miss very short peaks; `VmHWM` is the preferred process high-water mark when readable. File-backed model mappings can already be counted in RSS, so the manifest deliberately does **not** add package size to RSS.

### Contexts and KV growth are separate measurements

At b10829, `llama-bench` has no `-c` option: its normal benchmark context is `n_prompt + n_gen` (640 tokens for the default 512/128 workload). The runner does not pass an invalid flag or label that as 4096/8192 context evidence.

For every requested context, it instead performs a separate noninteractive `llama-cli -c CONTEXT -p Hello -n 0 --single-turn --no-warmup --perf` run and polls that process. Context-to-context RSS deltas are recorded next to the requested context and are **not** called KV-only bytes: allocator behavior, mappings, and runtime noise are included. Each context also gets a fixed-workload llama-bench run for aligned raw logs and thermal/RSS observations; its JSON remains a 512/128 benchmark.

### Optional one-token llama-cli run

Add `--one-token` to make each context probe generate one token with prompt `Hello`:

```bash
python3 "/Users/varundaiya/CI-1/Alternate direction/scripts/android_bench.py" \
  --adb /absolute/path/to/adb --serial DEVICE_SERIAL \
  --model "$ARTIFACTS/model-tq2_0-pure.gguf" \
  --llama-bench "$ANDROID_BUILD/bin/llama-bench" \
  --llama-cli "$ANDROID_BUILD/bin/llama-cli" \
  --output-dir "$ARTIFACTS/android-tq2_0-run-002" \
  --contexts 512 4096 8192 --one-token
```

Only well-formed `llama_perf` prompt-eval and first-eval lines are parsed, into explicitly named internal timing fields. Otherwise timing is `unmeasured_unparseable`; raw logs remain available. These internal values and whole-process adb wall time are not end-to-end TTFT. **`ttft_seconds` remains null/unmeasured** until a real timestamped generation path measures request start through first emitted token, including the intended tokenization and sampling scope.

### Energy

Energy is always `unmeasured` in this implementation. Battery percentage is not a power monitor and is never converted to joules. A future energy result needs a validated, timestamped power monitor, synchronization with the benchmark interval, integration of power over time, and raw monitor evidence. Thermal readings alone do not supply energy.

## 5. Acceptance on an actual 4 GB device

Analytical size calculations and host unit tests are not deployment evidence. On the intended physical 4 GB device, collect and review all of the following:

- [ ] Exact model/SoC/ABI/RAM/build fingerprint and pinned binary provenance.
- [ ] Actual GGUF bytes and SHA256, with remote package verification and adequate free storage.
- [ ] Clean conversion logs with no Q4_0/F16/F32 fallback; explicit audit of embeddings, output, 1D tensors, and exception tensors.
- [ ] pp512 and tg128 tokens/second with repetitions, backend, raw JSON, and llama-bench limitations attached.
- [ ] Sampled RSS and VmHWM for every run, plus device RAM headroom and no process/system OOM. Do not infer total-device memory from one process.
- [ ] Separate 512, 4096, and 8192 context runs, with raw per-context RSS and clearly qualified KV-growth deltas.
- [ ] Thermal-zone traces and sustained behavior under the intended repetitions; a cold short run is not sustained-performance evidence.
- [ ] Quality evaluation of the exact converted artifact against its BF16 baseline; size and speed do not demonstrate quality.
- [ ] TTFT reported only if a real first-token wall-timing path is later implemented and run.
- [ ] Energy reported only from a valid power monitor; otherwise leave it unmeasured.

A model fitting as a file, a calculated bpw value, or a successful host test does not establish that it fits or performs acceptably on 4 GB Android.

## 6. Offline development checks

From `/Users/varundaiya/CI-1`:

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="Alternate direction" \
  python3 -m unittest discover -s "Alternate direction/tests" -p 'test_android.py' -v
bash -n "Alternate direction/scripts/convert_to_ternary_gguf.sh"
PYTHONDONTWRITEBYTECODE=1 python3 "Alternate direction/scripts/android_bench.py" --help
```

These checks exercise parsing and command construction only. They do not execute adb, a model, an Android binary, or a quantizer.
