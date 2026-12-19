#!/usr/bin/env bash
# Optional Task 5f/5g on a Colab T4: mixed KV cache (K q8_0, V q4_0) vs f16 KV.
# Same stack as Fatima's local runs (scripts/run_local_tasks.py on the fatima branch):
# Q8_0 + prompt cache + filter, 16k window, thinking on, 12 test tasks + long_extra, seeds 1-3.
# The only change between the two conditions is the KV cache type. Flash attention is on for
# both, because llama.cpp needs it for a quantized V cache.
set -uo pipefail
LOG() { echo "[$(date -u +%H:%M:%S)] $*"; }
STATUS=/content/kv_status.txt
step() { echo "$*" > "$STATUS"; LOG "=== $*"; }

UPSTREAM=https://github.com/WajahatRiaz/g7a1-ai-edge-devices-project
PIN=e2685e04c59cfa2b63842d7a21da16cc7dd4f139   # fatima branch, 20 Dec 01:21 PKT
EXPECT_LLAMA=d1eb0debaddc9f9246ee884653ee3a7764f60b77
SHA_Q8=674c649e75de6785e7d3551a5b32a213ee1b39c80cd28cf4a2276d5829c7570a
SEEDS=${SEEDS:-"1 2 3"}

step "1/6 clone fatima branch at $PIN"
cd /content
[[ -d kv/.git ]] || git clone -q "$UPSTREAM" kv || exit 1
cd kv
git fetch -q origin fatima && git checkout -q -f "$PIN" || exit 1
LOG "repo HEAD $(git rev-parse HEAD)"
git submodule update --init --depth 1 || git submodule update --init || exit 1
LLAMA_HEAD=$(git -C third_party/llama.cpp rev-parse HEAD)
LOG "llama.cpp $LLAMA_HEAD (expected $EXPECT_LLAMA)"
[[ "$LLAMA_HEAD" == "$EXPECT_LLAMA" ]] || { LOG "llama.cpp commit mismatch"; exit 1; }

step "2/6 python env"
apt-get -qq update >/dev/null && apt-get -qq install -y libcurl4-openssl-dev pkg-config python3-venv >/dev/null
[[ -x .venv/bin/python ]] || python3 -m venv --system-site-packages --without-pip .venv
[[ -x .venv-convert/bin/python ]] || python3 -m venv --system-site-packages --without-pip .venv-convert
source .venv/bin/activate
python -c "import requests, yaml" || pip -q install -r requirements.txt || exit 1
BFCL_PATH="$PWD/third_party/gorilla/berkeley-function-call-leaderboard"
SP=$(python -c 'import site; print(site.getsitepackages()[0])')
echo "$BFCL_PATH" > "$SP/a1_bfcl.pth"; echo "$PWD/src" > "$SP/a1_agent_src.pth"
sed -n '/^python - "\${BFCL_PATH}/,/^PY$/p' setup.sh | sed '1s/.*/python - "$BFCL_PATH\/bfcl_eval\/eval_checker\/multi_turn_eval\/func_source_code\/long_context.py" <<'"'"'PY'"'"'/' > /tmp/cap.sh
BFCL_PATH="$BFCL_PATH" bash /tmp/cap.sh || exit 1
python -c "from a1_agent.schemas import load_bfcl_tool_docs as f; print('tools', len(f(['TradingBot','MessageAPI'])))" || exit 1

step "3/6 build llama.cpp (CUDA, all flash-attention KV types)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || { LOG "no GPU"; exit 1; }
rm -rf third_party/llama.cpp/tools/ui
if [[ ! -x build/llama.cpp/bin/llama-server || ! -x build/llama.cpp/bin/llama-quantize ]]; then
  cmake -S third_party/llama.cpp -B build/llama.cpp -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON \
    -DGGML_CUDA_FA_ALL_QUANTS=ON -DCMAKE_CUDA_ARCHITECTURES=75 -DLLAMA_BUILD_TESTS=OFF \
    -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=ON -DLLAMA_BUILD_TOOLS=ON -DLLAMA_OPENSSL=ON \
    -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF > /content/kv_cmake.log 2>&1 || { tail -30 /content/kv_cmake.log; exit 1; }
  cmake --build build/llama.cpp -j "$(nproc)" --target llama-server llama-quantize >> /content/kv_cmake.log 2>&1 || { tail -30 /content/kv_cmake.log; exit 1; }
fi
LOG "built: $(ls build/llama.cpp/bin | tr '\n' ' ')"

step "4/6 BF16 convert + Q8_0 quantize"
if [[ ! -f models/qwen3-1.7b-q8_0.gguf ]]; then
  [[ -f models/qwen3-1.7b-bf16.gguf ]] || ./scripts/download_and_convert_baseline.sh > /content/kv_convert.log 2>&1 || { tail -30 /content/kv_convert.log; exit 1; }
  ./scripts/quantize_weights.sh Q8_0 > /content/kv_quant.log 2>&1 || { tail -20 /content/kv_quant.log; exit 1; }
fi
GOT=$(sha256sum models/qwen3-1.7b-q8_0.gguf | cut -d' ' -f1)
if [[ "$GOT" == "$SHA_Q8" ]]; then LOG "Q8 HASH MATCHES PI"; echo "Q8 MATCH $GOT" > /content/kv_hash.txt
else LOG "Q8 HASH DIFFERS $GOT"; echo "Q8 DIFFERS $GOT" > /content/kv_hash.txt; fi

step "5/6 add the mixed-KV condition"
python - <<'PY' || exit 1
from pathlib import Path
p = Path("scripts/run_local_tasks.py")
s = p.read_text(encoding="utf-8")
if "free_long_filter_kvq8q4" not in s:
    s = s.replace('    "free_long_filter": (Q8, True, FILTER, False),\n',
                  '    "free_long_filter": (Q8, True, FILTER, False),\n'
                  '    "free_long_filter_kvq8q4": (Q8, True, FILTER, False),\n', 1)
    s = s.replace('    "5b": [', '    "kv": ["free_long_filter", "free_long_filter_kvq8q4"],\n    "5b": [', 1)
    s = s.replace('    cfg["server"]["port"] = port\n',
                  '    cfg["server"]["port"] = port\n'
                  '    if name.endswith("_kvq8q4"):\n'
                  '        cfg["server"]["cache_type_k"], cfg["server"]["cache_type_v"] = "q8_0", "q4_0"\n', 1)
    p.write_text(s, encoding="utf-8")
assert s.count("free_long_filter_kvq8q4") == 2 and '"q8_0", "q4_0"' in s
print("patched run_local_tasks.py")
PY

step "6/6 running kv: f16 vs K q8_0/V q4_0, seeds $SEEDS"
export LLAMA_ARG_N_GPU_LAYERS=99 LLAMA_ARG_FLASH_ATTN=on
python scripts/run_local_tasks.py kv --seeds $SEEDS --workers 2 --out /content/kv_results > /content/kv_run.log 2>&1
LOG "run exit=$?"
cp /content/kv_results/summary.md /content/kv_summary.md 2>/dev/null
cat /content/kv_summary.md 2>/dev/null
step "DONE"
