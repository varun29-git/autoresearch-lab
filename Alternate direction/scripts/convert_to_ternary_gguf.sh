#!/usr/bin/env bash
# Convert an existing local BF16 GGUF with the pinned llama.cpp quantizer.
set -euo pipefail

LLAMA_CPP_TAG="b10829"
LLAMA_CPP_COMMIT="5fdfa6282936576d2f352d4b97f397a109f207a6"

usage() {
    cat <<'EOF'
Usage:
  convert_to_ternary_gguf.sh --llama-cpp PATH --build-dir PATH \
    --input BF16.gguf --output NEW.gguf --type TQ1_0|TQ2_0 \
    [--threads N] [--imatrix FILE] [--tensor-type-file FILE] [--dry-run]

The source checkout must be exactly llama.cpp b10829 (commit
5fdfa6282936576d2f352d4b97f397a109f207a6). --pure is always enabled.
--dry-run invokes upstream size inspection and does not create a GGUF.
No input, output, log, checksum, or byte-count file is overwritten.
EOF
}

LLAMA_CPP=""
BUILD_DIR=""
INPUT=""
OUTPUT=""
TYPE=""
THREADS=""
IMATRIX=""
TENSOR_TYPE_FILE=""
DRY_RUN=0

while [[ $# -gt 0 ]]; do
    case "$1" in
        --llama-cpp) LLAMA_CPP=${2:?missing value for --llama-cpp}; shift 2 ;;
        --build-dir) BUILD_DIR=${2:?missing value for --build-dir}; shift 2 ;;
        --input) INPUT=${2:?missing value for --input}; shift 2 ;;
        --output) OUTPUT=${2:?missing value for --output}; shift 2 ;;
        --type) TYPE=${2:?missing value for --type}; shift 2 ;;
        --threads) THREADS=${2:?missing value for --threads}; shift 2 ;;
        --imatrix) IMATRIX=${2:?missing value for --imatrix}; shift 2 ;;
        --tensor-type-file) TENSOR_TYPE_FILE=${2:?missing value for --tensor-type-file}; shift 2 ;;
        --dry-run) DRY_RUN=1; shift ;;
        -h|--help) usage; exit 0 ;;
        *) echo "Unknown argument: $1" >&2; usage >&2; exit 2 ;;
    esac
done

if [[ -z "$LLAMA_CPP" || -z "$BUILD_DIR" || -z "$INPUT" || -z "$OUTPUT" || -z "$TYPE" ]]; then
    usage >&2
    exit 2
fi
if [[ "$TYPE" != "TQ1_0" && "$TYPE" != "TQ2_0" ]]; then
    echo "--type must be TQ1_0 or TQ2_0" >&2
    exit 2
fi
if [[ -n "$THREADS" && ! "$THREADS" =~ ^[1-9][0-9]*$ ]]; then
    echo "--threads must be a positive integer" >&2
    exit 2
fi
if [[ ! -f "$INPUT" ]]; then
    echo "Existing local BF16 GGUF not found: $INPUT" >&2
    exit 1
fi
if [[ -n "$IMATRIX" && ! -f "$IMATRIX" ]]; then
    echo "imatrix file not found: $IMATRIX" >&2
    exit 1
fi
if [[ -n "$TENSOR_TYPE_FILE" && ! -f "$TENSOR_TYPE_FILE" ]]; then
    echo "tensor-type file not found: $TENSOR_TYPE_FILE" >&2
    exit 1
fi
if [[ ! -d "$LLAMA_CPP" || ! -d "$BUILD_DIR" ]]; then
    echo "Pinned source and build directories must already exist" >&2
    exit 1
fi

ACTUAL_COMMIT=$(git -C "$LLAMA_CPP" rev-parse HEAD 2>/dev/null || true)
if [[ "$ACTUAL_COMMIT" != "$LLAMA_CPP_COMMIT" ]]; then
    echo "Source is not pinned $LLAMA_CPP_TAG ($LLAMA_CPP_COMMIT): ${ACTUAL_COMMIT:-not a git checkout}" >&2
    exit 1
fi

QUANTIZE="$BUILD_DIR/bin/llama-quantize"
if [[ ! -x "$QUANTIZE" ]]; then
    echo "Required prebuilt quantizer not found: $QUANTIZE" >&2
    exit 1
fi

OUTPUT_PARENT=$(dirname "$OUTPUT")
if [[ "$DRY_RUN" -eq 0 ]]; then
    mkdir -p "$OUTPUT_PARENT"
fi
if [[ ! -d "$OUTPUT_PARENT" ]]; then
    echo "Output parent does not exist: $OUTPUT_PARENT" >&2
    exit 1
fi
INPUT_CANONICAL="$(cd "$(dirname "$INPUT")" && pwd -P)/$(basename "$INPUT")"
OUTPUT_CANONICAL="$(cd "$OUTPUT_PARENT" && pwd -P)/$(basename "$OUTPUT")"
if [[ "$INPUT_CANONICAL" == "$OUTPUT_CANONICAL" ]]; then
    echo "Input and output paths must differ" >&2
    exit 1
fi
for artifact in "$OUTPUT" "$OUTPUT.log" "$OUTPUT.sha256" "$OUTPUT.bytes"; do
    if [[ -e "$artifact" ]]; then
        echo "Refusing to overwrite: $artifact" >&2
        exit 1
    fi
done

COMMAND=("$QUANTIZE" --pure)
if [[ -n "$IMATRIX" ]]; then
    COMMAND+=(--imatrix "$IMATRIX")
fi
if [[ -n "$TENSOR_TYPE_FILE" ]]; then
    COMMAND+=(--tensor-type-file "$TENSOR_TYPE_FILE")
fi
if [[ "$DRY_RUN" -eq 1 ]]; then
    COMMAND+=(--dry-run "$INPUT" "$TYPE")
else
    COMMAND+=("$INPUT" "$OUTPUT" "$TYPE")
fi
if [[ -n "$THREADS" ]]; then
    COMMAND+=("$THREADS")
fi

printf 'llama.cpp pin: %s (%s)\n' "$LLAMA_CPP_TAG" "$LLAMA_CPP_COMMIT"
printf 'Command:'
printf ' %q' "${COMMAND[@]}"
printf '\n'

TEMP_DIR=$(mktemp -d "$OUTPUT_PARENT/.convert-ternary.XXXXXX")
cleanup() {
    rm -rf "$TEMP_DIR"
}
trap cleanup EXIT
LOG_TEMP="$TEMP_DIR/conversion.log"
OUTPUT_TEMP="$TEMP_DIR/output.gguf"
if [[ "$DRY_RUN" -eq 0 ]]; then
    # Replace only the output argument while retaining type and optional threads.
    if [[ -n "$THREADS" ]]; then
        COMMAND[${#COMMAND[@]}-3]="$OUTPUT_TEMP"
    else
        COMMAND[${#COMMAND[@]}-2]="$OUTPUT_TEMP"
    fi
fi

set +e
"${COMMAND[@]}" 2>&1 | tee "$LOG_TEMP"
COMMAND_STATUS=${PIPESTATUS[0]}
set -e

if grep -Eiq 'required[[:space:]]+fallback[[:space:]]+quantization|falling[[:space:]]+back[[:space:]]+to[[:space:]]+(Q4_0|F16|F32)|must[[:space:]]+use[[:space:]]+F16[[:space:]]+due[[:space:]]+to[[:space:]]+unusual[[:space:]]+shape|not[[:space:]]+divisible[[:space:]]+by.*required[[:space:]]+for[[:space:]]+type' "$LOG_TEMP"; then
    echo "Quantization fallback warning detected; refusing artifact publication" >&2
    if [[ "$DRY_RUN" -eq 0 ]]; then
        ln "$LOG_TEMP" "$OUTPUT.log"
    fi
    exit 1
fi
if [[ "$COMMAND_STATUS" -ne 0 ]]; then
    echo "llama-quantize failed with exit status $COMMAND_STATUS" >&2
    if [[ "$DRY_RUN" -eq 0 ]]; then
        ln "$LOG_TEMP" "$OUTPUT.log"
    fi
    exit "$COMMAND_STATUS"
fi
if [[ "$DRY_RUN" -eq 1 ]]; then
    echo "Dry run complete: no GGUF or sidecars published"
    exit 0
fi
if [[ ! -f "$OUTPUT_TEMP" ]]; then
    ln "$LOG_TEMP" "$OUTPUT.log"
    echo "llama-quantize succeeded without creating an output" >&2
    exit 1
fi

if command -v sha256sum >/dev/null 2>&1; then
    SHA256=$(sha256sum "$OUTPUT_TEMP" | cut -d' ' -f1)
elif command -v shasum >/dev/null 2>&1; then
    SHA256=$(shasum -a 256 "$OUTPUT_TEMP" | cut -d' ' -f1)
else
    echo "sha256sum or shasum is required" >&2
    exit 1
fi
if stat -c '%s' "$OUTPUT_TEMP" >/dev/null 2>&1; then
    ACTUAL_BYTES=$(stat -c '%s' "$OUTPUT_TEMP")
else
    ACTUAL_BYTES=$(stat -f '%z' "$OUTPUT_TEMP")
fi

printf '%s  %s\n' "$SHA256" "$(basename "$OUTPUT")" > "$TEMP_DIR/sha256"
printf '%s\n' "$ACTUAL_BYTES" > "$TEMP_DIR/bytes"
ln "$OUTPUT_TEMP" "$OUTPUT"
ln "$LOG_TEMP" "$OUTPUT.log"
ln "$TEMP_DIR/sha256" "$OUTPUT.sha256"
ln "$TEMP_DIR/bytes" "$OUTPUT.bytes"
printf 'Published: %s\nSHA256: %s\nActual bytes: %s\n' "$OUTPUT" "$SHA256" "$ACTUAL_BYTES"
