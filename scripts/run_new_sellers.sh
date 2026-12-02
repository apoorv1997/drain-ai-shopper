#!/bin/sh
# Second round of LLM runs:
#   pay-your-bid with reserve 0.5, which drains buyers that bid their value and not buyers that learn,
#   and longer free phases (0.5, 0.6) for the 14B model.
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

wait_for() {
    while [ "$(available_memory_gb)" -lt "$1" ] || [ "$(free_disk_gb)" -lt 2 ]; do
        echo "$(date '+%F %T') waiting: memory $(available_memory_gb)/$1 GB, disk $(free_disk_gb)/2 GB"
        sleep 300
    done
}

llm() {
    python3 -u scripts/run_llm.py --seeds 5 "$@"
}

# 1. 7B, both history formats, against pay-your-bid
wait_for 8
echo "$(date '+%F %T') 7B pay-your-bid"
llm --model qwen2.5:7b --history both --rounds 200 --context 20480 --sellers paybid:0.5 --tag paybid
ollama stop qwen2.5:7b

# 2. 14B with running totals against pay-your-bid
wait_for 10
echo "$(date '+%F %T') 14B totals pay-your-bid"
llm --model qwen2.5:14b --history totals --rounds 200 --context 4096 --sellers paybid:0.5 --tag paybid

# 3. 14B with the full log against pay-your-bid (100 rounds, as before, so the log fits)
ollama stop qwen2.5:14b
wait_for 11
echo "$(date '+%F %T') 14B log pay-your-bid"
llm --model qwen2.5:14b --history log --rounds 100 --context 10240 --sellers paybid:0.5 --tag paybid

# 4. 14B with totals, longer free phases; added to the existing sweep file
ollama stop qwen2.5:14b
wait_for 10
echo "$(date '+%F %T') 14B longer free phases"
llm --model qwen2.5:14b --history totals --rounds 200 --context 4096 --sellers bait:0.5,bait:0.6 --tag bait_sweep
ollama stop qwen2.5:14b

echo "$(date '+%F %T') new seller runs done"
