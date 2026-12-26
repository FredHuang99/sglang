#!/bin/bash
# CPU-only check of the real worker code (no GPU): real SGLang diffusion workers with tiny random-weight Wan2.1 and
# Wan2.2-TI2V models, two local agents standing for two machines, and smoke.py's steps (TE -> DiT -> VAE, noise
# regeneration, run start-up warm-up, DiT paused at step 10 and resumed on the other "machine" = same video).
# The DiT's math is replaced by a cheap deterministic function (site/sitecustomize.py): this checks PAVE's worker,
# transfer and pause/resume logic around SGLang, not the model. PE needs a GPU and is not covered here.
# For the pipelines in SP_PIPES (default HY_W21, the one whose Cornserve-style runs use SP2/SP4 workers) also smoke.py's
# overlap step (one-GPU worker: VAE during a DiT on the same worker) and sp step: a 2-rank DiT+VAE worker (gloo; parallel
# VAE decode with halo exchange), a VAE job during a DiT job, and pause/resume on that worker. SP_PIPES= turns it off.
#   PY=/path/to/python (torch, diffusers==0.37.0, transformers==5.3.0 and this branch's diffusion deps) WORK=/tmp/pave_cpu \
#   bash run.sh [HY_W21 QW_W22]
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
SRC=$(cd "$HERE/../../../.." && pwd)                 # .../python
PY=${PY:-python3}; WORK=${WORK:-/tmp/pave_cpu}; PIPES=${*:-HY_W21 QW_W22}; SP_PIPES=${SP_PIPES-HY_W21}
export PYTHONPATH="$HERE/site:$SRC"
mkdir -p "$WORK"
[ -f "$WORK/tinywan/model_index.json" ] || $PY "$HERE/make_tiny_wan.py" "$WORK/tinywan" > "$WORK/make_tiny.log" 2>&1
[ -f "$WORK/tinywan22/model_index.json" ] || $PY "$HERE/make_tiny_wan22.py" "$WORK/tinywan" "$WORK/tinywan22" >> "$WORK/make_tiny.log" 2>&1
cat > "$WORK/cluster_cpu.json" <<JSON
{"name": "cpu_harness", "orchestrator_host": "127.0.0.1", "orchestrator_port": 7290,
 "nodes": {"a100_80g-01": {"host": "127.0.0.1", "data_ip": "127.0.0.1", "agent_port": 7101},
           "h100-01": {"host": "127.0.0.1", "data_ip": "127.0.0.1", "agent_port": 7102}},
 "node_alias": {"a100_40g-01": "a100_80g-01"}, "cpu_te_node": "h100-01", "cpu_worker_cuda_visible": {"h100-01": ""}, "te_cpu_threads": 1, "python": "$PY",
 "env": {"PYTHONPATH": "$PYTHONPATH", "HF_HUB_OFFLINE": "1", "OMP_NUM_THREADS": "1", "HARNESS_DIT_SLEEP_S": "0.05"},
 "models": {"pe7b": {"path": "/nonexistent"}, "qwen2.5-14b": {"path": "/nonexistent"},
            "wan2.1-t2v-1.3b": {"path": "$WORK/tinywan", "server_args": {"model_id": "Wan2.1-T2V-1.3B-Diffusers"}},
            "wan2.2-ti2v-5b": {"path": "$WORK/tinywan22", "server_args": {"model_id": "Wan2.2-TI2V-5B-Diffusers"}}},
 "video": {"W21": {"height": 64, "width": 64, "num_frames": 5, "num_inference_steps": 12, "fps": 16},
           "W22": {"height": 128, "width": 128, "num_frames": 5, "num_inference_steps": 12, "fps": 24}},
 "diffusion_device": "cpu", "weights_in_shm": false, "transport": "tcp", "pool_mb": 64, "regen_noise": true,
 "cache_const": true, "save_samples": 3, "sample_dir": "$WORK/samples", "gpu_sample_ms": 0, "kill_grace_s": 2.0,
 "ready_timeout_s": 600, "prompt_seed": 0}
JSON
rc_all=0
for PIPE in $PIPES; do
  rm -rf "$WORK/agent"; mkdir -p "$WORK/agent/a" "$WORK/agent/b" "$WORK/samples"
  $PY -m sglang.pave_ae.agent --port 7101 --log-dir "$WORK/agent/a" > "$WORK/agent_a.out" 2>&1 & A=$!
  $PY -m sglang.pave_ae.agent --port 7102 --log-dir "$WORK/agent/b" > "$WORK/agent_b.out" 2>&1 & B=$!
  for i in $(seq 1 90); do grep -q "pave agent" "$WORK/agent_a.out" 2>/dev/null && grep -q "pave agent" "$WORK/agent_b.out" 2>/dev/null && break; sleep 1; done
  STEPS=diffusion,noise,warmup,migrate; want_sp=0; tag=""
  case " $SP_PIPES " in *" $PIPE "*) STEPS=$STEPS,overlap,sp; want_sp=1; tag=" (with overlap, SP2)";; esac
  (cd "$SRC" && timeout 1500 $PY -m sglang.pave_ae.smoke --cluster "$WORK/cluster_cpu.json" --pipeline "$PIPE" \
      --steps $STEPS --node0 a100_80g-01 --node1 h100-01 --gpu0 0 --gpu1 1 --sp-gpus 0,1 --out "$WORK/smoke_$PIPE") \
      > "$WORK/smoke_$PIPE.log" 2>&1
  rc=$?
  kill $A $B 2>/dev/null; wait $A $B 2>/dev/null
  ok=$(grep -c '"identical": true\|"same_video_as_uninterrupted": true' "$WORK/smoke_$PIPE.log")
  sp_ok=$(grep -c '^sp ok' "$WORK/smoke_$PIPE.log"); ov_ok=$(grep -c '^overlap {' "$WORK/smoke_$PIPE.log")
  if [ $rc -eq 0 ] && [ "$ok" -ge 2 ] && [ "$sp_ok" -ge "$want_sp" ] && [ "$ov_ok" -ge "$want_sp" ]; then echo "OK   $PIPE$tag"
  else echo "FAIL $PIPE (exit $rc; see $WORK/smoke_$PIPE.log and $WORK/agent/*/)"; rc_all=1; fi
done
exit $rc_all
