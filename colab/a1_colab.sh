#!/usr/bin/env bash
# Host-side accuracy for Group 7 A1 on a Colab GPU (spec line 131: accuracy may run on a host
# with identical weights and pipeline). Mirrors setup.sh + download_and_convert_baseline.sh +
# quantize_weights.sh, but builds llama.cpp with CUDA. Verifies GGUF bytes against the Pi hashes.
set -uo pipefail
LOG() { echo "[$(date -u +%H:%M:%S)] $*"; }
STATUS=/content/a1_status.txt
step() { echo "$*" > "$STATUS"; LOG "=== $*"; }

UPSTREAM=https://github.com/WajahatRiaz/g7a1-ai-edge-devices-project
EXPECT_MAIN=fb1044fd313d999bfc16f9ace430d5f78a023456
EXPECT_LLAMA=d1eb0debaddc9f9246ee884653ee3a7764f60b77
SHA_BF16=7b147f8d7b909659bccc3c3aa27be7185166aa33ae2ac985e99dcdbb3b88a74f
SHA_Q8=674c649e75de6785e7d3551a5b32a213ee1b39c80cd28cf4a2276d5829c7570a
SHA_Q4=0763af7008ddc074af7c09de1d12f803049b7bb52a461458a888ef31b64ac878
CONFIGS=${CONFIGS:-"experiments/q8_prompt_cache baseline experiments/q4_k_m experiments/thinking_off_q8_cache"}

step "1/7 clone repo"
cd /content
if [[ ! -d repo/.git ]]; then
  git clone -q https://github.com/engrAbdullahQureshi/g7a1-ai-edge-devices-project repo || exit 1
fi
cd repo
git fetch -q "$UPSTREAM" main && git checkout -q -f -B colab FETCH_HEAD || exit 1
LOG "repo HEAD $(git rev-parse HEAD) = upstream main (checked against $EXPECT_MAIN: $(git merge-base --is-ancestor $EXPECT_MAIN HEAD 2>/dev/null && echo contains || echo MISSING))"
git submodule update --init --depth 1 || git submodule update --init || exit 1
LLAMA_HEAD=$(git -C third_party/llama.cpp rev-parse HEAD)
LOG "llama.cpp $LLAMA_HEAD (expected $EXPECT_LLAMA)"
[[ "$LLAMA_HEAD" == "$EXPECT_LLAMA" ]] || { LOG "llama.cpp commit mismatch"; exit 1; }

step "2/7 python env (same as setup.sh)"
apt-get -qq update >/dev/null && apt-get -qq install -y libcurl4-openssl-dev pkg-config python3-venv >/dev/null
# Colab's python has no ensurepip: reuse its preinstalled packages (requests, PyYAML, torch, transformers)
[[ -x .venv/bin/python ]] || python3 -m venv --system-site-packages --without-pip .venv
[[ -x .venv-convert/bin/python ]] || python3 -m venv --system-site-packages --without-pip .venv-convert
source .venv/bin/activate
python -c "import requests, yaml" || pip -q install -r requirements.txt || exit 1
BFCL_PATH="$PWD/third_party/gorilla/berkeley-function-call-leaderboard"
SP=$(python -c 'import site; print(site.getsitepackages()[0])')
echo "$BFCL_PATH" > "$SP/a1_bfcl.pth"; echo "$PWD/src" > "$SP/a1_agent_src.pth"
# same filler cap as setup.sh
sed -n '/^python - "\${BFCL_PATH}/,/^PY$/p' setup.sh | sed '1s/.*/python - "$BFCL_PATH\/bfcl_eval\/eval_checker\/multi_turn_eval\/func_source_code\/long_context.py" <<'"'"'PY'"'"'/' > /tmp/cap.sh
BFCL_PATH="$BFCL_PATH" bash /tmp/cap.sh || exit 1
python -c "from a1_agent.schemas import load_bfcl_tool_docs as f; print('tools', len(f(['TradingBot','MessageAPI'])))" || exit 1

step "3/7 build llama.cpp with CUDA"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || { LOG "no GPU"; exit 1; }
while pgrep -f "cmake --build build/llama.cpp" >/dev/null; do LOG "waiting for running build..."; sleep 30; done
if [[ ! -x build/llama.cpp/bin/llama-server || ! -x build/llama.cpp/bin/llama-quantize ]]; then
  cmake -S third_party/llama.cpp -B build/llama.cpp -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON \
    -DCMAKE_CUDA_ARCHITECTURES=75 -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF \
    -DLLAMA_BUILD_SERVER=ON -DLLAMA_BUILD_TOOLS=ON -DLLAMA_OPENSSL=ON -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF > /content/cmake.log 2>&1 || { tail -30 /content/cmake.log; exit 1; }
  cmake --build build/llama.cpp -j "$(nproc)" --target llama-server llama-quantize >> /content/cmake.log 2>&1 || { tail -30 /content/cmake.log; exit 1; }
fi
LOG "built: $(ls build/llama.cpp/bin | tr '\n' ' ')"

step "4/7 download HF + convert BF16 (download_and_convert_baseline.sh)"
if [[ ! -f models/qwen3-1.7b-bf16.gguf ]]; then
  ./scripts/download_and_convert_baseline.sh > /content/convert.log 2>&1 || { tail -30 /content/convert.log; exit 1; }
fi
check() { local f=$1 want=$2 got; got=$(sha256sum "$f" | cut -d' ' -f1)
  if [[ "$got" == "$want" ]]; then LOG "HASH MATCH  $f"; echo "MATCH $f" >> /content/a1_hashes.txt
  else LOG "HASH DIFFERS $f got=$got want=$want"; echo "DIFFERS $f got=$got" >> /content/a1_hashes.txt; fi; }
: > /content/a1_hashes.txt
check models/qwen3-1.7b-bf16.gguf $SHA_BF16

step "5/7 quantize Q8_0 + Q4_K_M (quantize_weights.sh)"
[[ -f models/qwen3-1.7b-q8_0.gguf ]] || ./scripts/quantize_weights.sh Q8_0 > /content/quant.log 2>&1 || { tail -20 /content/quant.log; exit 1; }
[[ -f models/qwen3-1.7b-q4_k_m.gguf ]] || ./scripts/quantize_weights.sh Q4_K_M >> /content/quant.log 2>&1 || { tail -20 /content/quant.log; exit 1; }
check models/qwen3-1.7b-q8_0.gguf $SHA_Q8
check models/qwen3-1.7b-q4_k_m.gguf $SHA_Q4

step "6/7 accuracy runs: $CONFIGS"
export LLAMA_ARG_N_GPU_LAYERS=99 PORT=8091  # Colab itself listens on 8080
for c in $CONFIGS; do
  cfg=configs/$c.yaml; name=$(basename "$c")
  pkill -f llama-server; sleep 2
  A1_CONFIG=$cfg nohup ./scripts/start_server.sh > /content/server_$name.log 2>&1 &
  for i in $(seq 1 120); do curl -sf http://127.0.0.1:8091/health >/dev/null && break; sleep 2; done
  curl -sf http://127.0.0.1:8091/health >/dev/null || { LOG "server did not start for $name"; tail -20 /content/server_$name.log; continue; }
  grep -m1 -i "offloaded" /content/server_$name.log | sed 's/^/    /'
  step "6/7 running $name (12 test tasks)"
  A1_RESULTS_DIR=/content/results/$name python scripts/run_harness.py --config "$cfg" --split test \
    --base-url http://127.0.0.1:8091 > /content/run_$name.log 2>&1
  LOG "$name exit=$? ($(ls /content/results/$name/test 2>/dev/null | wc -l) session logs)"
done
pkill -f llama-server

step "7/7 summary"
python - <<'PY' | tee /content/a1_accuracy.md
import json, glob, os
print("| config | task | session success | turns ok | first failed turn | error |")
print("|---|---|---|---|---|---|")
tot = {}
for d in sorted(glob.glob("/content/results/*/test")):
    name = d.split("/")[-2]
    for f in sorted(glob.glob(d + "/*.json")):
        s = json.load(open(f)); sc = s.get("scores") or {}
        ok, n = sc.get("turns_ok"), sc.get("turns_total")
        t = tot.setdefault(name, [0, 0, 0, 0])
        t[0] += 1; t[1] += bool(s.get("success")); t[2] += ok or 0; t[3] += n or 0
        print(f"| {name} | {s['task_id']} | {s.get('success')} | {ok}/{n} | {sc.get('first_failed_turn')} | {(s.get('error') or '')[:60]} |")
print()
print("| config | tasks | sessions succeeded | per-turn accuracy |")
print("|---|---|---|---|")
for k, (n, ss, ok, tt) in tot.items():
    print(f"| {k} | {n} | {ss}/{n} | {ok}/{tt} = {ok/tt:.1%} |" if tt else f"| {k} | {n} | {ss}/{n} | - |")
print()
print(open("/content/a1_hashes.txt").read())
PY
step "DONE"
