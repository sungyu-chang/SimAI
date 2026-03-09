#!/usr/bin/env bash
#
# profile_hopper_gpu.sh — Collect compute & network profiling data on Hopper (H100) GPUs
#
# This script runs the full profiling pipeline needed by SimAI/Vidur to simulate
# LLM inference on NVIDIA Hopper GPUs. It profiles:
#   1. MLP (feed-forward) kernels
#   2. Attention kernels (prefill + decode)
#   3. Collective communication (all_reduce, send_recv)
#   4. CPU overhead (scheduling, sampling, detokenization)
#
# After profiling, the results are copied into the data/profiling/ directory
# structure expected by the simulator, so simulations can later run on CPUs only.
#
# Usage:
#   ./scripts/profile_hopper_gpu.sh [OPTIONS]
#
# Options:
#   --num_gpus <N>            Number of GPUs available (default: 8)
#   --models <m1 m2 ...>      Models to profile (space-separated, quoted)
#   --skip_mlp                Skip MLP profiling
#   --skip_attention          Skip attention profiling
#   --skip_collectives        Skip collectives profiling
#   --skip_cpu_overhead       Skip CPU overhead profiling
#   --network_device <name>   Network device label (default: h100_dgx)
#   --dry_run                 Print commands without executing
#   --help                    Show this help message
#
# Prerequisites:
#   - NVIDIA Hopper GPU(s) (H100 / H800)
#   - CUDA toolkit installed
#   - Python environment with vidur + sarathi-serve dependencies
#   - Ray installed (for distributed profiling)
#
# Example:
#   # Profile all default models on 8 H100 DGX GPUs
#   ./scripts/profile_hopper_gpu.sh --num_gpus 8
#
#   # Profile only Llama-3-8B with 4 GPUs, skip collectives
#   ./scripts/profile_hopper_gpu.sh --num_gpus 4 --models "meta-llama/Meta-Llama-3-8B" --skip_collectives
#

set -euo pipefail

# ==============================================================================
# Configuration defaults
# ==============================================================================
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
VIDUR_DIR="$REPO_ROOT/vidur-alibabacloud"

NUM_GPUS=8
NETWORK_DEVICE="h100_dgx"
COMPUTE_DEVICE="h100"
DRY_RUN=false
SKIP_MLP=false
SKIP_ATTENTION=false
SKIP_COLLECTIVES=false
SKIP_CPU_OVERHEAD=false

# Default models: all models currently supported by SimAI/Vidur
DEFAULT_MODELS=(
    "microsoft/phi-2"
    "internlm/internlm-20b"
    "Qwen/Qwen-72B"
    "meta-llama/Llama-2-7b-hf"
    "codellama/CodeLlama-34b-Instruct-hf"
    "meta-llama/Llama-2-70b-hf"
    "meta-llama/Meta-Llama-3-8B"
    "meta-llama/Meta-Llama-3-70B"
)
MODELS=()

# Tensor parallel degrees to profile
TP_DEGREES="1 2 4 8"

# Maximum tokens for MLP profiling
MAX_TOKENS=4096

# Maximum sequence length for attention profiling
MAX_SEQ_LEN=4096
MAX_BATCH_SIZE=128

# Collectives profiling config
COLLECTIVES_WORKERS_PER_NODE="1,2,4,8"

# ==============================================================================
# Parse arguments
# ==============================================================================
while [[ $# -gt 0 ]]; do
    case "$1" in
        --num_gpus)
            NUM_GPUS="$2"; shift 2 ;;
        --models)
            shift
            while [[ $# -gt 0 && ! "$1" =~ ^-- ]]; do
                MODELS+=("$1"); shift
            done
            ;;
        --network_device)
            NETWORK_DEVICE="$2"; shift 2 ;;
        --skip_mlp)
            SKIP_MLP=true; shift ;;
        --skip_attention)
            SKIP_ATTENTION=true; shift ;;
        --skip_collectives)
            SKIP_COLLECTIVES=true; shift ;;
        --skip_cpu_overhead)
            SKIP_CPU_OVERHEAD=true; shift ;;
        --dry_run)
            DRY_RUN=true; shift ;;
        --help|-h)
            head -40 "$0" | tail -n +2 | sed 's/^# \?//'
            exit 0
            ;;
        *)
            echo "ERROR: Unknown option: $1" >&2
            exit 1
            ;;
    esac
done

# Use default models if none specified
if [[ ${#MODELS[@]} -eq 0 ]]; then
    MODELS=("${DEFAULT_MODELS[@]}")
fi

# Adjust workers-per-node based on available GPUs
if [[ $NUM_GPUS -lt 8 ]]; then
    # Build comma-separated list of powers of 2 up to NUM_GPUS
    COLLECTIVES_WORKERS_PER_NODE=""
    p=1
    while [[ $p -le $NUM_GPUS ]]; do
        if [[ -n "$COLLECTIVES_WORKERS_PER_NODE" ]]; then
            COLLECTIVES_WORKERS_PER_NODE="$COLLECTIVES_WORKERS_PER_NODE,$p"
        else
            COLLECTIVES_WORKERS_PER_NODE="$p"
        fi
        p=$((p * 2))
    done
fi

# ==============================================================================
# Helper functions
# ==============================================================================
TIMESTAMP=$(date +%Y-%m-%d_%H-%M-%S)
PROFILING_OUTPUT_DIR="$VIDUR_DIR/profiling_outputs"
DATA_DIR="$VIDUR_DIR/data/profiling"

log() {
    echo "[$(date '+%H:%M:%S')] $*"
}

run_cmd() {
    if [[ "$DRY_RUN" == true ]]; then
        echo "  [DRY RUN] $*"
    else
        "$@"
    fi
}

check_gpu() {
    if ! command -v nvidia-smi &>/dev/null; then
        echo "ERROR: nvidia-smi not found. Are NVIDIA drivers installed?" >&2
        exit 1
    fi

    local detected_gpus
    detected_gpus=$(nvidia-smi --query-gpu=count --format=csv,noheader,nounits | head -1)
    local gpu_name
    gpu_name=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)

    log "Detected GPU: $gpu_name (${detected_gpus} GPU(s))"

    if [[ ! "$gpu_name" =~ [Hh]100|[Hh]800|[Hh]opper ]]; then
        echo "WARNING: GPU '$gpu_name' may not be a Hopper-architecture GPU."
        echo "         This script is designed for H100/H800 Hopper GPUs."
        echo "         Profiling results will be saved under compute device '$COMPUTE_DEVICE'."
        read -r -p "Continue anyway? [y/N] " response
        if [[ ! "$response" =~ ^[Yy] ]]; then
            exit 1
        fi
    fi

    if [[ "$detected_gpus" -lt "$NUM_GPUS" ]]; then
        echo "WARNING: Requested $NUM_GPUS GPUs but only $detected_gpus detected."
        echo "         Adjusting NUM_GPUS to $detected_gpus."
        NUM_GPUS="$detected_gpus"
    fi
}

# ==============================================================================
# Print configuration summary
# ==============================================================================
print_config() {
    echo "============================================================"
    echo "  SimAI Hopper GPU Profiling"
    echo "============================================================"
    echo "  Timestamp:        $TIMESTAMP"
    echo "  Vidur directory:  $VIDUR_DIR"
    echo "  Number of GPUs:   $NUM_GPUS"
    echo "  Compute device:   $COMPUTE_DEVICE"
    echo "  Network device:   $NETWORK_DEVICE"
    echo "  TP degrees:       $TP_DEGREES"
    echo "  Max tokens (MLP): $MAX_TOKENS"
    echo "  Max seq len (attn): $MAX_SEQ_LEN"
    echo ""
    echo "  Models to profile:"
    for m in "${MODELS[@]}"; do
        echo "    - $m"
    done
    echo ""
    echo "  Steps:"
    [[ "$SKIP_MLP" == false ]]          && echo "    [x] MLP profiling"           || echo "    [ ] MLP profiling (skipped)"
    [[ "$SKIP_ATTENTION" == false ]]    && echo "    [x] Attention profiling"     || echo "    [ ] Attention profiling (skipped)"
    [[ "$SKIP_COLLECTIVES" == false ]]  && echo "    [x] Collectives profiling"   || echo "    [ ] Collectives profiling (skipped)"
    [[ "$SKIP_CPU_OVERHEAD" == false ]] && echo "    [x] CPU overhead profiling"  || echo "    [ ] CPU overhead profiling (skipped)"
    echo "============================================================"
    echo ""
}

# ==============================================================================
# Step 1: MLP Profiling
# ==============================================================================
run_mlp_profiling() {
    log "=== Step 1/4: MLP Profiling ==="

    local models_arg=""
    for m in "${MODELS[@]}"; do
        models_arg="$models_arg $m"
    done

    run_cmd python "$VIDUR_DIR/vidur/profiling/mlp/main.py" \
        --models $models_arg \
        --num_gpus "$NUM_GPUS" \
        --num_tensor_parallel_workers $TP_DEGREES \
        --max_tokens "$MAX_TOKENS" \
        --output_dir "$PROFILING_OUTPUT_DIR"

    # Copy results to data directory
    if [[ "$DRY_RUN" == false ]]; then
        local mlp_output_dir
        mlp_output_dir=$(ls -td "$PROFILING_OUTPUT_DIR"/mlp/*/ 2>/dev/null | head -1)
        if [[ -n "$mlp_output_dir" ]]; then
            for m in "${MODELS[@]}"; do
                local src="$mlp_output_dir/$m/mlp.csv"
                local dst="$DATA_DIR/compute/$COMPUTE_DEVICE/$m"
                if [[ -f "$src" ]]; then
                    mkdir -p "$dst"
                    cp "$src" "$dst/mlp.csv"
                    log "  Copied MLP data: $dst/mlp.csv"
                else
                    log "  WARNING: MLP output not found for $m at $src"
                fi
            done
        fi
    fi

    log "MLP profiling complete."
}

# ==============================================================================
# Step 2: Attention Profiling
# ==============================================================================
run_attention_profiling() {
    log "=== Step 2/4: Attention Profiling ==="

    local models_arg=""
    for m in "${MODELS[@]}"; do
        models_arg="$models_arg $m"
    done

    run_cmd python "$VIDUR_DIR/vidur/profiling/attention/main.py" \
        --models $models_arg \
        --num_gpus "$NUM_GPUS" \
        --num_tensor_parallel_workers $TP_DEGREES \
        --max_seq_len "$MAX_SEQ_LEN" \
        --max_batch_size "$MAX_BATCH_SIZE" \
        --output_dir "$PROFILING_OUTPUT_DIR"

    # Copy results to data directory
    if [[ "$DRY_RUN" == false ]]; then
        local attn_output_dir
        attn_output_dir=$(ls -td "$PROFILING_OUTPUT_DIR"/attention/*/ 2>/dev/null | head -1)
        if [[ -n "$attn_output_dir" ]]; then
            for m in "${MODELS[@]}"; do
                local src="$attn_output_dir/$m/attention.csv"
                local dst="$DATA_DIR/compute/$COMPUTE_DEVICE/$m"
                if [[ -f "$src" ]]; then
                    mkdir -p "$dst"
                    cp "$src" "$dst/attention.csv"
                    log "  Copied attention data: $dst/attention.csv"
                else
                    log "  WARNING: Attention output not found for $m at $src"
                fi
            done
        fi
    fi

    log "Attention profiling complete."
}

# ==============================================================================
# Step 3: Collectives (Network) Profiling
# ==============================================================================
run_collectives_profiling() {
    log "=== Step 3/4: Collectives Profiling ==="

    # Ensure Ray is running
    if [[ "$DRY_RUN" == false ]]; then
        if ! ray status &>/dev/null 2>&1; then
            log "Starting Ray head node..."
            ray start --head
            log "Ray started. If profiling across multiple nodes, run on worker nodes:"
            log "  ray start --address <head-ip>:<port>"
        else
            log "Ray cluster already running."
        fi
    fi

    # Profile all_reduce (needed for tensor parallelism)
    log "Profiling all_reduce collective..."
    run_cmd python "$VIDUR_DIR/vidur/profiling/collectives/main.py" \
        --num_workers_per_node_combinations $COLLECTIVES_WORKERS_PER_NODE \
        --collective all_reduce \
        --output_dir "$PROFILING_OUTPUT_DIR"

    # Profile send_recv (needed for pipeline parallelism)
    log "Profiling send_recv collective..."
    run_cmd python "$VIDUR_DIR/vidur/profiling/collectives/main.py" \
        --num_workers_per_node_combinations $COLLECTIVES_WORKERS_PER_NODE \
        --collective send_recv \
        --output_dir "$PROFILING_OUTPUT_DIR"

    # Profile all_gather (needed for expert parallelism)
    log "Profiling all_gather collective..."
    run_cmd python "$VIDUR_DIR/vidur/profiling/collectives/main.py" \
        --num_workers_per_node_combinations $COLLECTIVES_WORKERS_PER_NODE \
        --collective all_gather \
        --output_dir "$PROFILING_OUTPUT_DIR"

    # Profile reduce_scatter (needed for expert parallelism)
    log "Profiling reduce_scatter collective..."
    run_cmd python "$VIDUR_DIR/vidur/profiling/collectives/main.py" \
        --num_workers_per_node_combinations $COLLECTIVES_WORKERS_PER_NODE \
        --collective reduce_scatter \
        --output_dir "$PROFILING_OUTPUT_DIR"

    # Copy results to data directory
    if [[ "$DRY_RUN" == false ]]; then
        local net_dst="$DATA_DIR/network/$NETWORK_DEVICE"
        mkdir -p "$net_dst"

        # Find the most recent collective output directories and copy CSVs
        for collective in all_reduce send_recv all_gather reduce_scatter; do
            local coll_dir
            coll_dir=$(ls -td "$PROFILING_OUTPUT_DIR"/collective/*/ 2>/dev/null | head -1)
            local src="$coll_dir/${collective}.csv"
            if [[ -f "$src" ]]; then
                # Vidur expects "allreduce.csv" (no underscore) for all_reduce
                local dst_name="${collective}.csv"
                if [[ "$collective" == "all_reduce" ]]; then
                    dst_name="allreduce.csv"
                fi
                cp "$src" "$net_dst/$dst_name"
                log "  Copied collective data: $net_dst/$dst_name"
            fi
        done
    fi

    log "Collectives profiling complete."
}

# ==============================================================================
# Step 4: CPU Overhead Profiling
# ==============================================================================
run_cpu_overhead_profiling() {
    log "=== Step 4/4: CPU Overhead Profiling ==="

    local models_arg=""
    for m in "${MODELS[@]}"; do
        models_arg="$models_arg $m"
    done

    run_cmd python "$VIDUR_DIR/vidur/profiling/cpu_overhead/main.py" \
        --models $models_arg \
        --num_tensor_parallel_workers $TP_DEGREES \
        --max_batch_size "$MAX_BATCH_SIZE" \
        --output_dir "$PROFILING_OUTPUT_DIR"

    # Copy results to data directory
    if [[ "$DRY_RUN" == false ]]; then
        local cpu_output_dir
        cpu_output_dir=$(ls -td "$PROFILING_OUTPUT_DIR"/cpu_overhead/*/ 2>/dev/null | head -1)
        if [[ -n "$cpu_output_dir" ]]; then
            for m in "${MODELS[@]}"; do
                local src="$cpu_output_dir/$m/cpu_overhead.csv"
                local dst="$DATA_DIR/compute/$COMPUTE_DEVICE/$m"
                if [[ -f "$src" ]]; then
                    mkdir -p "$dst"
                    cp "$src" "$dst/cpu_overhead.csv"
                    log "  Copied CPU overhead data: $dst/cpu_overhead.csv"
                else
                    log "  WARNING: CPU overhead output not found for $m"
                fi
            done
        fi
    fi

    log "CPU overhead profiling complete."
}

# ==============================================================================
# Main
# ==============================================================================
main() {
    cd "$VIDUR_DIR"

    print_config
    check_gpu

    local start_time=$SECONDS

    [[ "$SKIP_MLP" == false ]]          && run_mlp_profiling
    [[ "$SKIP_ATTENTION" == false ]]    && run_attention_profiling
    [[ "$SKIP_COLLECTIVES" == false ]]  && run_collectives_profiling
    [[ "$SKIP_CPU_OVERHEAD" == false ]] && run_cpu_overhead_profiling

    local elapsed=$(( SECONDS - start_time ))
    echo ""
    log "============================================================"
    log "  All profiling complete! (${elapsed}s elapsed)"
    log "============================================================"
    log ""
    log "Profiling data has been saved to:"
    log "  Raw outputs:  $PROFILING_OUTPUT_DIR/"
    log "  Simulator data: $DATA_DIR/"
    log ""
    log "Directory structure:"
    if [[ "$DRY_RUN" == false ]]; then
        find "$DATA_DIR" -type f -name "*.csv" 2>/dev/null | sort | while read -r f; do
            log "    $f"
        done
    else
        log "    (dry run — no files created)"
    fi
    log ""
    log "You can now run simulations on CPU-only machines using this data."
    log "Example:"
    log "  python -m vidur.main \\"
    log "    --replica_config_model_name meta-llama/Meta-Llama-3-8B \\"
    log "    --replica_config_tensor_parallel_size 4 \\"
    log "    --random_forrest_execution_time_predictor_config_backend vidur"
}

main "$@"
