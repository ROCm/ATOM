# 2026-12-19: the recipe 8K/1K bench plus --save-detailed and --seed, the seed taken from the run label (RESULT_DIR .../c4s1 -> seed 1; no s<N> -> 0), so repeats on one server use fresh prompts and miss the prefix cache.
SEED=$(basename $RESULT_DIR | sed -n "s/^c[0-9]*s\([0-9]*\)$/\1/p"); SEED=${SEED:-0}
mkdir -p $RESULT_DIR
python3 -m atom.benchmarks.benchmark_serving \
  --model=$MODEL_PATH --backend=vllm --base-url=http://127.0.0.1:$PORT \
  --dataset-name=random --random-input-len=8192 --random-output-len=1024 --random-range-ratio=0.8 \
  --max-concurrency=$CONC --num-prompts=$((CONC * 10)) --num-warmups=$((CONC * 2)) \
  --request-rate=inf --ignore-eos --trust-remote-code \
  --save-result --result-dir=$RESULT_DIR --result-filename=raw.json \
  --percentile-metrics="ttft,tpot,itl,e2el" --save-detailed --seed=$SEED
