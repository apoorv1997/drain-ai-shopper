#!/bin/sh
# Every LLM experiment in the report, one after another. Needs Ollama with both models pulled.
# Before each experiment it waits until the Mac has enough memory and disk free.
# Each run is saved as it finishes, so rerunning this script picks up where it stopped.
# To keep it running after the terminal closes, start it in its own session and keep the Mac awake:
#   perl -MPOSIX -e 'setsid; exec @ARGV' caffeinate -i sh scripts/run_all_llm.sh >> results/logs/run_all_llm.log 2>&1 &
cd "$(dirname "$0")/.."
trap 'echo "$(date "+%F %T") stopped by a signal"; exit 1' HUP INT TERM

# GB the system could hand out now: free + inactive + speculative + purgeable pages
available_memory_gb() {
    vm_stat | awk '/page size of/ {size = $8}
        /Pages free|Pages inactive|Pages speculative|Pages purgeable/ {gsub(/\./, "", $NF); pages += $NF}
        END {printf "%d", pages * size / 1073741824}'
}

free_disk_gb() {
    df -g / | awk 'NR == 2 {print $4}'
}

# wait_for <memory GB> <disk GB>: check every 5 minutes until both are available
wait_for() {
    while [ "$(available_memory_gb)" -lt "$1" ] || [ "$(free_disk_gb)" -lt "$2" ]; do
        echo "$(date '+%F %T') waiting: memory $(available_memory_gb)/$1 GB, disk $(free_disk_gb)/$2 GB"
        sleep 300
    done
    echo "$(date '+%F %T') starting: memory $(available_memory_gb) GB, disk $(free_disk_gb) GB"
}

# 1. 7B, both history formats at 200 rounds (about 6.5 GB)
wait_for 8 3
python3 -u scripts/run_llm.py --model qwen2.5:7b --history both --rounds 200 --seeds 5 --context 20480
ollama stop qwen2.5:7b

# 2. 14B, totals history: the default bait (37% free) and two shorter bait phases (about 10 GB)
wait_for 11 3
python3 -u scripts/run_llm.py --model qwen2.5:14b --history totals --rounds 200 --seeds 5 --context 4096
python3 -u scripts/run_llm.py --model qwen2.5:14b --history totals --rounds 200 --seeds 5 --context 4096 \
    --sellers bait:0.1,bait:0.2 --tag bait_sweep

# 3. 14B, both history formats at 100 rounds (about 11 GB; a 200-round log does not fit in 18 GB)
wait_for 12 3
python3 -u scripts/run_llm.py --model qwen2.5:14b --history both --rounds 100 --seeds 5 --context 10240
ollama stop qwen2.5:14b

echo "$(date '+%F %T') all experiments done"
