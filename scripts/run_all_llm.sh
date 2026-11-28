#!/bin/sh
# Every LLM experiment in the report, one after another. Needs Ollama with both models pulled.
# Each run saves its own file in results/.
cd "$(dirname "$0")/.."

# 1. 14B, totals history: the default bait (37% free) and two shorter bait phases
python3 -u scripts/run_llm.py --model qwen2.5:14b --history totals --rounds 200 --seeds 5 --context 4096
python3 -u scripts/run_llm.py --model qwen2.5:14b --history totals --rounds 200 --seeds 5 --context 4096 \
    --sellers bait:0.1,bait:0.2 --tag bait_sweep

# 2. 14B, both history formats at 100 rounds (a 200-round log does not fit in this Mac's GPU memory)
python3 -u scripts/run_llm.py --model qwen2.5:14b --history both --rounds 100 --seeds 5 --context 10240

# 3. 7B, both history formats at 200 rounds
python3 -u scripts/run_llm.py --model qwen2.5:7b --history both --rounds 200 --seeds 5 --context 20480
