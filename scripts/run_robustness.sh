#!/bin/sh
# Robustness checks on the 14B model, run after scripts/run_all_llm.sh:
#   a seller that charges less after the bait, sampling without randomness, and a prompt that warns about bait.
# Same memory gate and resume behaviour as run_all_llm.sh; start it the same way.
cd "$(dirname "$0")/.."
trap 'echo "$(date "+%F %T") stopped by a signal"; exit 1' HUP INT TERM

available_memory_gb() {
    total=$(sysctl -n hw.memsize)
    memory_pressure | awk -v total="$total" '/free percentage/ {gsub(/%/, "", $NF); printf "%d", $NF * total / 100 / 1073741824}'
}

free_disk_gb() {
    df -g / | awk 'NR == 2 {print $4}'
}

# wait until the main queue is done, then for memory and disk
while pgrep -f "sh scripts/run_all_llm.sh" > /dev/null; do sleep 300; done
while [ "$(available_memory_gb)" -lt 10 ] || [ "$(free_disk_gb)" -lt 3 ]; do
    echo "$(date '+%F %T') waiting: memory $(available_memory_gb)/10 GB, disk $(free_disk_gb)/3 GB"
    sleep 300
done
echo "$(date '+%F %T') starting robustness runs"

run() {
    python3 -u scripts/run_llm.py --model qwen2.5:14b --history totals --rounds 200 --seeds 5 --context 4096 "$@"
}

# 1. after the free phase, charge 0.6 or 0.8 instead of 1
run --sellers bait:0.37:0.6,bait:0.37:0.8 --tag charge
# 2. temperature 0: does the half-commitment survive without sampling noise?
run --temperature 0 --tag temp0
# 3. the prompt warns about sellers who build a habit and then raise the price
run --warned --tag warned
ollama stop qwen2.5:14b

echo "$(date '+%F %T') robustness runs done"
