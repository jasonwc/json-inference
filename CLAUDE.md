# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

json-inference: run, benchmark and compare models on the two-node DGX Spark
cluster (json-spark-1 = head / API, json-spark-2 = worker, 200G QSFP link
between them). The Sparks' OS, network and monitoring belong to json-lab
(`sparks/`), not here.

## Layout

- `cluster.toml`: how to reach the Sparks (SSH names, QSFP IPs, NCCL netdev/RoCE device/GID)
- `cluster-spark-2.toml`: WEEKEND-ONLY, json-spark-2 alone on loan (`INFERENCE_CLUSTER=spark-2`; no worker, shared `/srv/models`, API key, `[serve]` settings)
- `models/<name>.toml`: one serving setup per file; the file name is the model's API id
- `json_inference/`: the CLI, stdlib-only Python 3.11+
  - `cli.py`: argument parsing and subcommands
  - `config.py`: loading definitions
  - `engines.py`: `vllm` and `launcher` engines, detached remote jobs
  - `remote.py`: SSH runner for the Sparks
  - `bench.py`: benchmark and results table
  - `quality.py` + `quality_items.json`: `bench --quality`, a small deterministic quality suite (original items; results/<model>/quality-*.json)
  - `web.py`: `inference serve-ui`, the model-swap page at models.lab.json-lab.online (Authelia; models.json.lab redirects; runs on json-mini). json-spark-2's status page while it's on loan is lucifera's `spark/` (ddehling/lucifera), not here
  - `spark.py`: WEEKEND-ONLY `spark-serve` / `spark-stop`, run on json-spark-2 itself: several vLLM containers side by side, each with a port and a memory share
- `bin/inference`: runs the CLI from the checkout (the devshell puts `bin/` on PATH)
- `bin/install-box`: WEEKEND-ONLY, copies the committed CLI to `/opt/json-inference` on json-spark-2 (json-lab's `sparks/weekend.nix` runs it from there)
- `results/<model>/`: committed runs: `<timestamp>.json` (bench), `up-*.json` (switch time), `quality-*.json`, `tool-eval/<date>/`
- `docs/`: write-ups of benchmark sweeps and findings

## Key Commands

- `inference list | pull <m> | up <m> | bench <m> [--quality] | results | status | logs <m> [-f] | cancel <m> | sweep [m...] | down | serve-ui [--dry-run]`
- `python3 -m py_compile json_inference/*.py`: quick syntax check
- `nix flake check`: validate flake

## Conventions

- One model at a time: `up` always runs `down` first (big models use nearly all
  of both nodes' 128 GB unified memory). The exception is `spark-serve` on
  json-spark-2 while it's on loan, which budgets memory shares instead.
- The CLI runs on a LAN machine (devshell: x86_64-linux) and drives the Sparks over SSH (`bash -lc`, so
  system-manager's PATH is present). Long steps run under nohup on the Spark
  and are followed via their log in `~/json-inference/logs/`.
- vLLM containers follow NVIDIA's dgx-spark-playbooks (NGC image, Ray for
  TP=2, NCCL pinned to the QSFP netdev). Serve-time downloads are off
  (`HF_HUB_OFFLINE=1`); `pull` stages weights.
- Third-party recipes are wrapped with `engine = "launcher"` at a pinned
  commit, never vendored.
- New models: add a definition, `pull`, `up`, `bench`, then commit the
  definition and its results together.
- The swap page never pulls, benches or sweeps; test it with `--dry-run`, never by swapping the live model.
- Devshell activated via direnv (`use flake`).
