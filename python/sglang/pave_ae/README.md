# PAVE_AE: the main end-to-end experiment on real GPUs

Real-machine replay of the paper's main experiment (SLO attainment vs request rate, PAVE and the five baselines),
built so that the only difference from the simulator is where time comes from.

## How it is built

- `engine.py` — `LiveEngine` subclasses the simulator's `OsdiSimulator`. Routing, the six controllers, source
  selection, draining, migration bookkeeping, launch barriers and state checks are the simulator's code, unchanged.
  The backend reports when a request finished, when a migrated request actually stopped at its token / step
  boundary, and when a converted worker serves.
- `backends/profile.py` — emulated workers that take exactly the profile time. On the virtual clock a run
  reproduces the simulator request for request (`tests/test_parity.py`: 24/24 runs identical).
- `backends/real.py` — GPU workers: SGLang PE servers (TP1/TP2, cuda graphs for batch size 1, one request at a
  time, greedy, exact rewrite lengths), a CPU text-encoder worker and DiT / DiT+VAE workers (`workers/diffusion.py`,
  on the disaggregation roles). On a DiT+VAE worker the DiT and VAE take turns: a VAE job that arrives during a DiT
  job runs at its next denoising step boundary (two concurrent CUDA streams hid only 5.5% of the VAE's time on an
  RTX 5090 and made the VAE 2.5x slower). A DiT_VAE_Comb_SP2/SP4 placement (Cornserve-style on HY-W21 creates them at
  flips) is one worker over its 2 / 4 GPUs: one process per GPU, SGLang's sequence parallelism (Ulysses attention,
  parallel VAE decode); rank 0 takes the jobs and tells the other ranks what to run, in the same order on every rank.
  Rank 0 of such a worker reads the DiT and VAE weights and broadcasts them to the other ranks (the startup the
  simulator assumes for every policy; RTX 5090, 4 GPUs: 16.0 s instead of 33.5 s, same video); `"dit_weight_load":
  "default"` in the cluster file has every rank read them instead.
  During a run, a worker that exits or a job without progress for `stall_timeout_s` (900 s) fails the run (the
  matrix retries it). Before time zero (start-up warm-up) a worker that exits fails the start-up too, and a message
  to a worker that is gone fails what waits on it at once.
- Run start-up warm-up (not timed): one TE job, then every DiT worker gets its own copy of the TE output and runs 2
  denoising steps plus a decode on DiT+VAE workers, all DiT workers at the same time (`"warmup": "serial"` in the
  cluster file runs them one after another).
- DiT migration: `multimodal_gen/.../stages/denoising.py` stops at a denoising-step boundary on request and
  exports latents + the multistep (UniPC) solver state; the destination resumes at that step.
- PE migration: the request is aborted and re-prefilled on the destination with its prompt + produced tokens.
- Data plane (`workers/dataplane.py`): request tensors go worker -> worker, never through the orchestrator. Each
  worker has a pinned shared-memory pool; same machine = memcpy between pools, other machine = Mooncake RDMA (TCP
  into the pinned pool if Mooncake is missing). Moves start when a request enters a queue (prefetch); a lane is
  free when its compute ends; data on a worker about to be converted is moved off first. Negative-prompt embeddings
  are cached per DiT worker and the initial noise is regenerated from the seed, so TE sends only the prompt
  embeddings; DiT -> VAE on one GPU stays on the GPU.
- `uwm.py`, `uwm_loader.py` — Unified Weight Manager (cluster `"uwm": {"port": 7150, "prefetch": true}`; off by
  default): one process per node keeps PE weight layouts (SGLang's parameters for one model, TP size and rank) in GPU
  memory across PE workers. A PE server started with `--load-format pave_uwm` builds its model with the parameters on
  the meta device and binds them to the layout on its GPU through CUDA IPC (local: nothing is read); a layout on
  another GPU of the node is copied GPU to GPU first (peer); otherwise the worker reads the model files into the
  manager's buffer (host), which then stays on that GPU after the worker exits, also while the GPU serves DiT again.
  After a one-GPU PE comes up its layout is copied onto the node's one-GPU DiT GPUs (prefetch), the GPUs that flips
  convert to one-GPU PE workers. DiT weights are not cached on GPUs.
- `agent.py` — one per node: starts/stops workers (a converted GPU's new worker starts after the old one exited,
  2 s grace then SIGKILL, leftover shared memory removed), binds each worker to its GPU's NUMA node (the CPU TE and
  the orchestrator get dedicated cores), keeps model files in `/dev/shm`, `preflight` checks (including other users'
  GPU processes). GPU sampling is off in timed runs (`gpu_sample_ms` > 0 for a functional demo only). An agent
  stopped by SIGTERM / SIGINT / SIGHUP first stops its workers (they run in their own sessions and would keep
  their GPUs).

## Experiment settings (same as the simulation)

`assets/settings.json`: trace = 10 min warm-up (short phase) + 5 min short + 20 min long; rewrite lengths HY 512 /
1840, QW 128 / 870 tokens; input 128 (HY) / 16 (QW) random token ids; SLO = 5x idle latency; stop at
min(all scored requests finished, last scored arrival + SLO). Request lists: `assets/requests/seed{8,3,0}`
(seed 8 default = best of 20 seeds for HY-W21 + QW-W22, disclosed; seed 3 = best for all four pipelines).
Run order: `assets/plans/seed8_HY_W21_QW_W22.csv` (72 runs) and `seed3_all4.csv`. AWS runs (decided 12-27): only
PAVE, Static, Helix-style and DynamoLLM-style (the strongest runtime baseline in the main-figure simulation on both
pipelines) measure gains on real GPUs, `seed8_HY_W21_QW_W22_aws4.csv` (48 runs, about 41 h); Cornserve- and
Splitwise-style are checked for function on the RTX 5090s (`rtx5090_*_HY_W21_all6.csv`) and stay simulated.
Video: W21 480x832, 81 frames; W22 704x1280, 121 frames; 50 steps (cluster file `video`).

## Tests without GPUs

- `tests/test_parity.py`: LiveEngine + emulated workers on the virtual clock = the simulator, request for request.
- `tests/fake_e2e.py`: the real backend end to end with fake workers (two local agents as two nodes, scaled clock):
  every video hash must equal an uninterrupted request's and every PE token stream must equal greedy generation
  without interruption (checks DiT state transfer and PE abort + re-prefill), plus no worker errors.

- `tests/cpu_harness/run.sh`: the real worker code without a GPU: real SGLang diffusion workers (TE, DiT, VAE) with
  tiny random-weight Wan2.1 / Wan2.2-TI2V models, two local agents as two machines, smoke.py's diffusion, noise,
  warm-up and pause/resume steps for both pipelines, and for HY-W21 the sp step on a 2-rank worker (gloo). Run it
  after changing worker or data-plane code.
- `tests/test_uwm.py`: the Unified Weight Manager with fake GPUs in shared memory: worker processes build a model
  with its parameters on the meta device and bind them to the manager's buffer (host load + commit, local, peer copy,
  prefetch, release, drop); every output must equal a normal load.
- `tests/test_sp_group.py`: the n-GPU worker's rank-0 -> rank channel over gloo (any dtype, nested lists, dropped
  jobs, cross-rank checks). `tests/fake_e2e.py --sp-smoke 2,4 --cases`: smoke.py's sp step with fake 2- and 4-rank
  workers (every job's result compared across ranks).

## Bring-up on a new cluster

1. Environment on every node: the official SGLang image for the base commit (or the same pip env), then
   `pip install -e python --no-deps` from branch `PAVE_AE`. Check: `python -c "import sglang.pave_ae, torch;
   print(torch.cuda.get_arch_list())"`.
2. Cluster file: copy `assets/clusters/rtx5090_2x8.example.json`, fill hosts and model paths. The CPU TE runs on
   `cpu_te_node` (cores `te_cpus`, `te_cpu_threads` threads); for several TE replicas list one slot per replica
   instead: `"te_workers": [{"node": ..., "cpus": ..., "threads": ...}, ...]` (replica k uses slot k; GPU workers on
   a node keep off the TE cores of that node).
3. Agents: on every node `python -m sglang.pave_ae.agent --port 7100 --log-dir <big disk>/pave_ae/agent`.
   Then `python -m sglang.pave_ae.runner preflight --cluster cluster.json` (GPUs free? RDMA up? env OK?).
4. Smoke test (orchestrator node): `python -m sglang.pave_ae.smoke --cluster cluster.json --pipeline HY_W21
   --node0 <A> --node1 <B>`. Expect `noise.identical`, `migrate.same_video_as_uninterrupted` and
   `pe_migrate.ok` all true. `--steps sp --node0 <A> --sp-gpus 0,1` (then `0,1,2,3`) checks an n-GPU DiT+VAE worker:
   a full request, its warm-up, a VAE job during another request's DiT on that worker (it must finish first) and
   pause/resume on it; expect `sp ok` (every video equal to the first one). `--steps overlap --node0 <A> --gpu0 0`
   measures what a VAE job sent during a DiT on a one-GPU DiT+VAE worker costs that DiT (`vae_hidden`: 1 nothing,
   0 the VAE's time alone; about 0 since the VAE takes a turn at a step boundary) and how long the VAE takes; the sp
   step reports the same for an n-GPU worker. `--steps spload --node0 <A> --sp-gpus 0,1,2,3` starts the n-GPU worker
   once per weight-load mode (startup, load time, the mode in effect on each rank, one full request each; expect
   `spload ok`: same video, broadcast in effect on every rank). `--steps warmup --warmup-gpus 2,3 --warmup-modes
   serial,parallel` times the start-up warm-up on 4 DiT+VAE workers both ways (after one untimed round).
   `--steps uwm --node0 <A> --gpu0 0 --gpu1 1` starts a one-GPU PE worker normally, then through the Unified Weight
   Manager three times (host, local, peer); expect `uwm ok` (64 greedy tokens equal in all four starts).
5. Profile this cluster (keeps allocations, replaces timings):
   `python -m sglang.pave_ae.profile_tool --cluster cluster.json --pipeline HY_W21 --out inputs_here
   --hardware a100_80g=a100_80g-01 --hardware h100=h100-01`
   then `PAVE_AE_INPUTS=inputs_here python -m sglang.pave_ae.requests_gen --c0-from-profiles --out requests_here`.
   The tool writes the measured tables into `inputs_here/<ilp>/profiles.json` and then re-evaluates every stored
   layout (deployments, flip endpoints, cached menu plans) against them (`rebase.py`: same GPUs and templates, new
   stage times and capacities, new profile fingerprint; CPU TE replicas raised only if the new TE time cannot keep up).
   Rebuild an overlay later without measuring: `--from-measured inputs_here/profile_measured_HY_W21.json`;
   `--startup-from h100=a100_80g` takes start-up times from the other node (e.g. one node was busy with other jobs);
   `--cpu-te-min N` asks for N TE replicas.
   A check on fewer GPUs than the stored two 8-GPU nodes needs its own allocations: `python -m sglang.pave_ae.resolve
   solve --inputs inputs_here --pipeline HY_W21 --node a100_80g-01=a100_80g:8 --node h100-01=h100:4 --out in84`
   solves them with the same ILP (only the templates the real backend runs) and writes them over the pipeline's case;
   `resolve apply --case <name>` installs a stored solution from `assets/cases/` instead (identical on every machine).
   Both remove the pipeline's cached menu plans, so Helix- and Cornserve-style do not run on the result. A node
   whose free GPUs are not 0..n-1 gets `"gpu_map": [physical GPU per logical GPU]` in the cluster file (logical ids
   are also what smoke/profile_tool/overhead take on that node).
6. Simulator prediction for this cluster: `PAVE_AE_INPUTS=inputs_here PAVE_AE_REQUESTS=requests_here
   python -m sglang.pave_ae.runner matrix --backend profile --plan assets/plans/seed8_HY_W21_QW_W22.csv --out sim_here`.
7. Real runs: same command with `--backend real --cluster cluster.json --out runs_here [--status-repo <git dir>]`.
   A real run prints one progress line a minute (`progress_every_s` in the cluster file): run clock / stop time,
   arrived, finished and scored requests, flips so far, and busy/lanes/queued per stage.
   `assets/plans/rtx5090_HY_W21_check.csv`: the three HY_W21 runs (seed 8) of the RTX 5090 function check; its
   sim_* columns come from the simulator on that cluster's re-profiled inputs. The 8 + 4 GPU variant uses
   `clusters/rtx5090_8p4.example.json`, the case `cases/rtx5090_8p4` and `plans/rtx5090_8p4_HY_W21_check.csv`
   (.35 GPUs 4-7); the 8 + 3 variant the same names with `8p3` (.35 GPUs 5-7); the 7 + 4 variant (`7p4`: .36 without
   its failed GPU 6, .35 GPUs 4-7, four runs at 0.9x C0) after `python -m sglang.pave_ae.gpu_probe --gpus ...` on each
   node: CUDA's and nvidia-smi's GPU numbers must agree (the workers pick GPUs by that number) and cards of one
   model should show the same matmul rate (locked clocks show up as a lower rate).
   A card that falls off the bus (nvidia-smi: "Unable to determine the device handle") stops CUDA from starting in every
   process that can see it, whatever CUDA_VISIBLE_DEVICES says (.36, 2026-12-27: no device on all its GPUs), until a
   reboot. Keep such a card out of the container, not just out of gpu_map: create the container with only the good GPUs
   (`docker --gpus '"device=GPU-<uuid>,..."'`); inside it they are numbered 0..n-1 (`clusters/rtx5090_7p4c.example.json`
   for .36 without GPU 6; `rtx5090_7p4` is for a container that sees all eight with GPU 6 alive and unused). SGLang reads
   CUDA_VISIBLE_DEVICES as numbers (it asks NVML about them), so GPUs are chosen by number, not UUID, inside a container.
   NCCL and SGLang's diffusion runtime also walk every GPU NVML lists at start-up (the runtime now skips one it cannot
   read): `gpu_probe --gpus ... --stack` checks that walk, the SGLang import and an NCCL all-reduce on 1 and 2 GPUs
   before a run (`stack ok`). When a card falls off the bus (kernel: Xid 79, then Xid 154 "Node Reboot Required" on
   every GPU), `gpu_diag.sh` writes the after-the-fact report (Xid lines, PCIe state, BMC log, our worker errors) and
   `sudo bash hw_probe.sh` the configuration the GPU-drop threads on GitHub and the NVIDIA forums ask about (BMC
   event-log state, every BMC sensor and PSU FRU, PCIe error masks and retimers of each GPU link, GPU power limits and
   replay/power-brake counters, driver parameters, Xid lines of the last boots, card model clues such as subsystem id
   and fan count, BIOS settings visible from Linux; `-r` also asks the BMC over Redfish, read-only, for PSU models and
   redundancy mode, firmware versions and the BIOS settings, with `hw_query.py`, standard library only, which also runs
   on a laptop on the management network); `hw_probe.sh -t SECONDS` logs GPU
   power, clocks, temperature and PCIe link each second, BMC and PSU input power, counters and kernel Xid lines on the
   host during a load test such as `gpu_probe --gpus ... --seconds 900 --parallel` (all listed GPUs loaded at once).
   `plans/rtx5090_6p4_HY_W21_all6.csv` (case `cases/rtx5090_6p4`, .36 GPUs 0-5) is the
   fallback if a second .36 GPU has to go; on 6 + 4 the HY_W21 flip adds only 4% at the long length (1840 tokens; 17% on
   7 + 4), so PAVE does not flip there (simulator, any rate). Qwen-W22 on another check cluster: `resolve solve --inputs
   <QW inputs> --pipeline QW_W22 --node a100_40g-01=a100_40g:<n> --node h100-01=h100:4 --templates PE_TP1_Only
   PE_TP2_Only DiT_VAE_Comb_SP1_Only DiT_SP1_Only`, then `resolve menu`, `requests_gen --c0-from-profiles` and
   `checkplan --rate 0.7`.
   Order: Static, PAVE, Helix-style per pipeline first, then DynamoLLM-/Splitwise-style, Cornserve-style last.
   Every policy on a check cluster: after `resolve apply` run `resolve menu --inputs in74 --pipeline HY_W21 --sp
   assets/profiles/rtx5090_sp_HY_W21.json` (the plans Helix- and Cornserve-style pick from, solved on that cluster
   with its measured 2-/4-GPU DiT+VAE timings; the other policies' predictions do not change), then
   `plans/rtx5090_7p4_HY_W21_all6.csv` (or `8p4`): the six policies once each at 0.9x C0, about 4.3 h.
   A failed run is retried once; re-running skips finished runs. `runner fill` writes the real columns.

## What a run leaves (runs/<pipeline>-<policy>-r<rate>-s<seed>/)

`run.json` (config, commit, host, input checksums, worker launches with startup times, control-loop CPU time and
journal cost), `summary.json` (attainment at 5x, latency percentiles, flips, the simulator's prediction for the same
request file), `requests.csv`, `attempts.jsonl.gz`, `flips.json`, `events.jsonl.gz` (simulator schema),
`backend/jobs.jsonl` (every PE/TE/DiT/VAE job with orchestrator and worker wall times, video SHA-256 per request).
Each node keeps worker logs and the GPU samples under the agent log dir, and the first decoded videos as mp4.
