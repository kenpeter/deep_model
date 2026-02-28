#!/usr/bin/env bash
# Usage:
#   ./train.sh              - start training (default args)
#   ./train.sh --monitor    - monitor current training progress
#   ./train.sh [options]    - start training with custom args
#
# Options:
#   --monitor       Watch current run instead of starting new one
#   --env ENV       Environment (default: ant_big_maze)
#   --steps N       Total env steps (default: 10000000)
#   --depth N       Critic/Actor depth (default: 64)
#   --skip N        Skip connections (default: 4)
#   --batch N       Batch size (default: 256)
#   --epochs N      Number of epochs (default: 100)

SCALING_CRL_DIR="/home/kenpeter/work/scaling-crl"
RUNS_DIR="$SCALING_CRL_DIR/runs"
TOTAL_STEPS=10000000
PREFILL_STEPS=539648
STEPS_PER_EPOCH=63488
TOTAL_EPOCHS=100

# Defaults
MONITOR=false
ENV="ant_big_maze"
EVAL_ENV="ant_big_maze_eval"
STEPS=10000000
DEPTH=1000
SKIP=4
BATCH=256
EPOCHS=100

while [[ $# -gt 0 ]]; do
    case $1 in
        --monitor) MONITOR=true;        shift ;;
        --env)     ENV="$2"; EVAL_ENV="${2}_eval"; shift 2 ;;
        --steps)   STEPS="$2";          shift 2 ;;
        --depth)   DEPTH="$2";          shift 2 ;;
        --skip)    SKIP="$2";           shift 2 ;;
        --batch)   BATCH="$2";          shift 2 ;;
        --epochs)  EPOCHS="$2";         shift 2 ;;
        *) echo "Unknown arg: $1"; exit 1 ;;
    esac
done

monitor() {
    local interval=${1:-30}
    echo "Monitoring training (refresh every ${interval}s)... Ctrl+C to exit"
    while true; do
        local run=$(ls -dt "$RUNS_DIR"/*/  2>/dev/null | head -1)
        clear
        echo "================================================"
        echo "  Scaling-CRL Training Monitor"
        echo "================================================"
        if [ -z "$run" ]; then
            echo "  No runs found in $RUNS_DIR"
        else
            local latest=$(ls -t "$run"step_*.pkl 2>/dev/null | head -1)
            if [ -f "$run/final.pkl" ]; then
                echo "  STATUS: DONE"
            elif [ -z "$latest" ]; then
                echo "  Run: $(basename ${run%/})"
                echo "  Waiting for first checkpoint..."
            else
                local step=$(basename "$latest" | sed 's/step_//;s/\.pkl//')
                local pct=$(echo "scale=1; $step * 100 / $TOTAL_STEPS" | bc)
                local epoch=$(( (step - PREFILL_STEPS) / STEPS_PER_EPOCH ))
                [ $epoch -lt 0 ] && epoch=0
                local filled=$(echo "scale=0; $pct * 40 / 100" | bc)
                local bar=$(printf '%0.s█' $(seq 1 $filled) 2>/dev/null)$(printf '%0.s░' $(seq 1 $((40 - filled))) 2>/dev/null)
                local mins_ago=$(( ($(date +%s) - $(stat -c %Y "$latest")) / 60 ))
                local remaining=$(( (TOTAL_EPOCHS - epoch) * 8 ))
                local eta_h=$(( remaining / 60 ))
                local eta_m=$(( remaining % 60 ))
                local nckpts=$(ls "$run"step_*.pkl 2>/dev/null | wc -l)

                echo "  Run:    $(basename ${run%/})"
                echo ""
                echo "  [$bar] $pct%"
                echo ""
                echo "  Steps:  $(printf '%9s' $step) / $TOTAL_STEPS"
                echo "  Epoch:  $(printf '%9s' $epoch) / $TOTAL_EPOCHS"
                echo "  Checkpoints: $nckpts"
                echo ""
                echo "  Last update: ${mins_ago}m ago"
                echo "  ETA:    ~${eta_h}h ${eta_m}m"
                echo "  Status: TRAINING..."
            fi
        fi
        echo "================================================"
        sleep "$interval"
    done
}

if $MONITOR; then
    monitor 30
else
    echo "================================================"
    echo "  Scaling-CRL Training"
    echo "================================================"
    echo "  Env:    $ENV"
    echo "  Steps:  $STEPS"
    echo "  Depth:  $DEPTH  Skip: $SKIP"
    echo "  Batch:  $BATCH  Epochs: $EPOCHS"
    echo "================================================"
    echo ""
    cd "$SCALING_CRL_DIR"
    uv run train.py \
        --env_id "$ENV" \
        --eval_env_id "$EVAL_ENV" \
        --critic_depth "$DEPTH" \
        --actor_depth "$DEPTH" \
        --critic_skip_connections "$SKIP" \
        --actor_skip_connections "$SKIP" \
        --batch_size "$BATCH" \
        --total_env_steps "$STEPS" \
        --num_epochs "$EPOCHS"
fi
