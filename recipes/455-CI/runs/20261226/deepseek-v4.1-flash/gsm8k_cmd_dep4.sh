ACC_DIR=/results/deepseek-v4.1-flash/gsm8k_dep4
export OPENAI_API_KEY=EMPTY
pip install -q --no-deps --break-system-packages "lm-eval @ git+https://github.com/EleutherAI/lm-evaluation-harness.git@b315ef3b05176acc9732bb7fdec116abe1ecc476" > "$ACC_DIR/pip.log" 2>&1 || echo "pip install of lm-eval b315ef3 failed; using the image's lm-eval" >> "$ACC_DIR/pip.log"
python3 -c "import lm_eval; print('lm_eval', lm_eval.__version__, lm_eval.__file__)" >> "$ACC_DIR/pip.log" 2>&1
mkdir -p /tmp/infx_patch && cp /ci455/infx/lm_eval_sitecustomize.py /tmp/infx_patch/sitecustomize.py
PYTHONPATH=/tmp/infx_patch HF_HUB_OFFLINE=0 python3 -m lm_eval --model local-chat-completions \
  --apply_chat_template --tasks /ci455/infx/gsm8k.yaml --output_path "$ACC_DIR" --log_samples \
  --model_args "model=/models/DeepSeek-V4.1-Flash,base_url=http://127.0.0.1:8000/v1/chat/completions,api_key=EMPTY,eos_string=</s>,max_retries=5,num_concurrent=64,timeout=1800,tokenized_requests=False,max_length=1048576" \
  --gen_kwargs "max_tokens=16384,temperature=0" > "$ACC_DIR/lm_eval.log" 2>&1
