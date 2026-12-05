# json-inference

Run, benchmark and compare models on the two-node DGX Spark cluster. Each model
setup is one file in `models/`; the `inference` CLI stages it, serves it behind
an OpenAI-compatible endpoint on `json-spark-1.json.lab`, and benchmarks it.

The Sparks' OS, network and monitoring live in
[json-lab/sparks](https://github.com/jasonwc/json-lab) (private). This repo only
decides what runs on them.

## Use

```bash
direnv allow                        # devshell puts bin/ on PATH

inference list                      # model definitions
inference pull gpt-oss-120b         # stage image + weights on the Sparks (resumable; --no-wait to return early)
inference up gpt-oss-120b           # stop anything running, serve, wait until ready
inference bench gpt-oss-120b        # smoke + speed benchmark, saved to results/
inference bench gpt-oss-120b --quality  # quick quality suite (math, knowledge, instructions, recall)
inference results                   # latest result per model, side by side
inference status | logs <model> [-f] | down
inference cancel <model>            # stop its background downloads/boots on the Sparks
inference serve-ui [--dry-run]      # the model-swap web page (see below)
inference sweep [model...]          # up + bench each in turn (default all), skipping failures
```

The CLI runs on a LAN machine (the devshell is x86_64-linux) and drives the Sparks over SSH; long steps run
detached on the Sparks with their logs in `~/json-inference/logs/`.

Every model serves on `http://json-spark-1.json.lab:8000/v1`, which json-lab
also exposes as `http://inference.json.lab/v1`. The model id is the definition's
file name unless it sets `served_name`; `GET /v1/models` shows what is up.

One model runs at a time; `up` stops whatever else is running, because large
models take nearly all of both nodes' unified memory.

## Layout

```
cluster.toml       # how to reach the Sparks: SSH names, QSFP IPs, NCCL netdev/RoCE device
cluster-spark-2.toml # json-spark-2 alone while it's on loan (INFERENCE_CLUSTER=spark-2)
models/<name>.toml # one serving setup per file
json_inference/    # the CLI (stdlib-only Python 3.11+): cli, config, engines, remote (SSH), bench, quality, web, spark
bin/inference      # runs the CLI from the checkout
bin/spark-serve, bin/spark-stop, bin/install-box  # json-spark-2 on loan (below)
results/<model>/   # committed runs: <timestamp>.json (bench), up-*.json (switch time), quality-*.json, tool-eval/<date>/
docs/              # write-ups of benchmark sweeps and findings
```

## Model definitions

```toml
# models/<name>.toml
description = "..."
engine = "vllm"          # or "launcher"
nodes = 1                # 1 = json-spark-1 only, 2 = tensor parallel across both
port = 8000              # every model uses 8000, so inference.json.lab has one backend

[vllm]
image = "nvcr.io/nvidia/vllm:26.05-py3"
model = "openai/gpt-oss-120b"      # Hugging Face repo, optional `revision`
download_exclude = ["original/*", "metal/*"]
args = ["--max-model-len", "131072"]

[bench]
prefill_tokens = [2048, 8192, 32768]
```

- **vllm**: containers following NVIDIA's `dgx-spark-playbooks/playbook-vllm`,
  either one container on the head, or a Ray cluster over the QSFP link with
  `--tensor-parallel-size 2`. Weights live in each node's
  `~/.cache/huggingface`; serving runs offline, so `pull` must come first.
- **launcher**: a third-party recipe with its own scripts (`[launcher]` sets
  `repo`, a pinned `rev`, and its `pull`/`start`/`stop`/`logs` commands),
  checked out on the head under `~/json-inference/recipes/<name>`.
  `[launcher.env]` is appended to the recipe's `.env.example`, with
  `{head.cx7_ip}`-style placeholders filled from `cluster.toml`. The two-Spark
  DeepSeek, MiMo and Qwen definitions wrap
  [MiaAI-Lab](https://github.com/MiaAI-Lab)'s recipes this way.

## Benchmarks

`inference bench` measures, over streaming chat completions from wherever it
runs:

- **smoke**: 17 × 19 = 323
- **decode** (prose): time to first token and tokens/s for one 512-token stream
- **prefill**: prompt tokens/s at each `prefill_tokens` size, using random
  prompts so the prefix cache doesn't help
- **parallel**: aggregate tokens/s at 1, 2 and 4 concurrent streams
- **code**: single-stream and 4-stream decode on a coding prompt at temperature
  0, where speculative decoding helps most (prose at 0.7 is near its worst case)

`inference up` also records how long the switch took (`results/<model>/up-<timestamp>.json`,
shown as "start s" in `inference results`). Each benchmark run is saved as
`results/<model>/<timestamp>.json`, together with the
definition and repo revision it ran with, and committed so models can be
compared over time. A new model's definition and its first results are
committed together.

## Swapping from a browser

`inference serve-ui` serves a small page (json_inference/web.py) at
`https://models.lab.json-lab.online` (json-lab ingress with Authelia SSO, LAN +
WireGuard only; `models.json.lab` redirects there) from json-mini,
where it runs as the `inference-ui` systemd user service (json-workstation
`hosts/json-mini/inference-ui.nix`). It shows what's serving and vLLM's live
running/waiting requests, every definition with its latest benchmark, and
offers Swap (`inference up`) and Stop (`inference down`) with a confirmation,
since Byrdpip, Osty and voice lose the model while the Sparks switch.
The table also shows the
latest `--quality` score. One operation at a time; its log and
result live in `~/.local/state/json-inference/ui/`. Pull, bench and sweep stay
on the CLI.

Login: Authelia through the ingress (the page trusts `Remote-User` only from the
k3s nodes, `INFERENCE_UI_TRUSTED_PROXIES`). Direct access to json-mini:8091 uses
HTTP basic auth from `INFERENCE_UI_USER`/`INFERENCE_UI_PASSWORD` (12+ characters),
which the service renders from 1Password (vault json-lab, item "env: json-lab
.envrc") into `$XDG_RUNTIME_DIR/inference-ui/ui-auth` at start. Try the page without touching the
Sparks: `INFERENCE_UI_USER=me INFERENCE_UI_PASSWORD=... inference serve-ui --dry-run`.

## json-spark-2 on loan (weekend only)

While json-spark-2 is away from home on its own (no QSFP link, other people's
logins), `INFERENCE_CLUSTER=spark-2` points the CLI at `cluster-spark-2.toml`:
one node at `json-spark-2.local`, weights in the shared `/srv/models`, and the
API key in `/etc/spark/api-key` (vLLM requires it; the CLI reads it over SSH).
Two-Spark definitions refuse to run there; `up` still stops everything first.

On the box itself, `spark-serve <hf-model> [--port N] [--mem F] [vllm args]`
(json_inference/spark.py) serves any Hugging Face model next to the others: each
gets a port from 8000-8003 and a share of the unified memory
(`--gpu-memory-utilization`, default 0.8), and a model that would take the total
over 0.85 is refused. `spark-stop` lists them, `spark-stop <port>` stops one.
The status page there (http://json-spark-2.local:8091) is the guests' own:
`spark/` in Dieter's lucifera repo (ddehling/lucifera), with a list of what runs
on each port, installed with its `spark/install.sh`. It shows spark-serve's
containers by the labels below.

`bin/install-box` copies the committed CLI to `/opt/json-inference` on the box,
where json-lab's `sparks/weekend.nix` puts it on PATH and runs Open WebUI and
the login message. Drop `cluster-spark-2.toml`, `spark.py` and the
`bin/` helpers when the Spark is home.

## Clients

Anything OpenAI-compatible can use the endpoint. json-lab runs Open WebUI at
`chat.lab.json-lab.online` against it, and json-workstation configures opencode, pi and
DeepSeek's `dsh` with the Sparks as an extra provider alongside their hosted
ones.

