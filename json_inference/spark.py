"""spark-serve / spark-stop: serve Hugging Face models by hand on a lone Spark.

Runs on the Spark itself (json-spark-2 on loan, cluster-spark-2.toml). Several
models can run side by side, each in its own vLLM container on a port from
[serve].ports with its own share of the unified memory
(--gpu-memory-utilization); spark-serve refuses one that would take the total
over [serve].mem_total. The containers carry the same labels as `inference
up`'s, so `inference down` / `status` see them too, and so does the status page
(lucifera's spark/), which shows the port, share and user labels.

  spark-serve <hf-model> [--port N] [--mem F] [--image IMG] [--no-download] [--no-wait] [vllm args...]
  spark-stop [model|port|container ...] [--all]

Weights download to the cluster's hf_home (/srv/models, shared by the `spark`
group) as the calling user before the container starts; the container itself
never downloads. Extra arguments go to `vllm serve` unchanged.
"""

import argparse
import json
import os
import re
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from .config import Cluster, load_cluster
from .engines import LABEL, MEM_LABEL, PORT_LABEL, docker_base, gpu_mem_share

USER_LABEL = "json-inference.user"
# lucifera's spark/ runs some models as systemd services (they carry this label);
# spark-stop leaves those to systemctl, or systemd would only start them again.
UNIT_LABEL = "lucifera.unit"
READY_TIMEOUT_S = 45 * 60


def _cluster() -> Cluster:
    cluster = load_cluster()
    if not cluster.serve:
        raise SystemExit(f"{cluster.name} has no [serve] settings; spark-serve is for a lone Spark (INFERENCE_CLUSTER=spark-2)")
    return cluster


def running(cluster: Cluster) -> list[dict]:
    """Every labelled model container, with its port and memory share."""
    fmt = "\t".join(
        ["{{.Names}}", f'{{{{.Label "{LABEL}"}}}}', f'{{{{.Label "{PORT_LABEL}"}}}}', f'{{{{.Label "{MEM_LABEL}"}}}}',
         f'{{{{.Label "{USER_LABEL}"}}}}', f'{{{{.Label "{UNIT_LABEL}"}}}}', "{{.Status}}"]
    )  # fmt: skip
    out = subprocess.run(
        ["docker", "ps", "--filter", f"label={LABEL}", "--format", fmt], check=True, capture_output=True, text=True
    ).stdout
    rows = []
    for line in out.splitlines():
        name, model, port, mem, user, unit, status = (line.split("\t") + [""] * 7)[:7]
        # `inference up`'s two-Spark containers predate the port/mem labels.
        rows.append({
            "name": name, "model": model, "port": int(port) if port.isdigit() else 8000,
            "mem": float(mem) if mem else float(cluster.serve.get("mem_default", 0.8)),
            "user": user or "-", "unit": unit, "status": status,
        })  # fmt: skip
    return sorted(rows, key=lambda r: r["port"])


def print_running(rows: list[dict]) -> None:
    if not rows:
        print("nothing running")
        return
    print(f"{'PORT':<6} {'MEM':<5} {'USER':<10} {'MODEL':<48} STATUS")
    for r in rows:
        print(f"{r['port']:<6} {r['mem']:<5g} {r['user']:<10} {r['model']:<48} {r['status']}")
    print(f"total memory share {sum(r['mem'] for r in rows):g}")


def _port_free(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        try:
            s.bind(("0.0.0.0", port))
            return True
        except OSError:
            return False


def _api_key(cluster: Cluster) -> str:
    if not cluster.api_key_file:
        return ""
    try:
        return Path(cluster.api_key_file).read_text().strip()
    except OSError as e:
        raise SystemExit(f"can't read the API key ({e}); are you in the `spark` group? (log in again after being added)")


def _served(port: int, key: str) -> list[str]:
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/models", headers={"Authorization": f"Bearer {key}"})
    try:
        with urllib.request.urlopen(req, timeout=3) as r:
            return [m["id"] for m in json.load(r)["data"]]
    except (OSError, ValueError, KeyError):
        return []


def _docker_out(*args: str) -> str:
    return subprocess.run(["docker", *args], capture_output=True, text=True).stdout.strip()


def serve(argv: list[str]) -> None:
    cluster = _cluster()
    cfg = cluster.serve
    p = argparse.ArgumentParser(
        prog="spark-serve",
        description="Serve a Hugging Face model with vLLM alongside whatever else is running. "
        "Arguments after the model that spark-serve doesn't know go to `vllm serve`.",
    )
    p.add_argument("model", help="Hugging Face repo id (e.g. nvidia/...), or a local path")
    p.add_argument("--port", type=int, help=f"one of {cfg['ports']} (default: the first free one)")
    p.add_argument("--mem", type=float, help=f"share of the unified memory, 0-1 (default {cfg['mem_default']}); "
                   f"all models together stay under {cfg['mem_total']}")  # fmt: skip
    p.add_argument("--image", default=cfg["image"], help="vLLM image (default %(default)s)")
    p.add_argument("--revision", help="model revision (branch, tag or commit)")
    p.add_argument("--no-download", action="store_true", help="weights are already in the store")
    p.add_argument("--no-wait", action="store_true", help="return once the container starts")
    args, vllm_args = p.parse_known_args(argv)

    if any(a == "--port" or a.startswith("--port=") for a in vllm_args):
        raise SystemExit("use spark-serve's --port, not vllm's")
    in_args = gpu_mem_share(vllm_args)
    mem = float(in_args) if in_args else (args.mem if args.mem is not None else float(cfg["mem_default"]))
    if not 0 < mem < 1:
        raise SystemExit(f"--mem must be between 0 and 1, got {mem}")

    if args.port is not None and args.port not in cfg["ports"]:
        raise SystemExit(f"--port must be one of {cfg['ports']}")
    rows = running(cluster)
    used = sum(r["mem"] for r in rows)
    if used + mem > float(cfg["mem_total"]) + 1e-9:
        print_running(rows)
        raise SystemExit(
            f"\nnot enough memory: {used:g} is in use, this model asks for {mem:g}, the limit is {cfg['mem_total']}.\n"
            "Pick a smaller --mem, or spark-stop something first."
        )

    taken = {r["port"] for r in rows}
    if args.port is not None:
        if args.port in taken or not _port_free(args.port):
            raise SystemExit(f"port {args.port} is in use (spark-stop to see what's running)")
        port = args.port
    else:
        free = [pt for pt in cfg["ports"] if pt not in taken and _port_free(pt)]
        if not free:
            raise SystemExit(f"all of {cfg['ports']} are in use; spark-stop one first")
        port = free[0]

    key = _api_key(cluster)
    hf_home = os.path.expandvars(cluster.hf_home)
    if not args.no_download and not Path(args.model).exists():
        print(f"[spark-serve] downloading {args.model} to {hf_home} (once per model)", flush=True)
        cmd = ["hf", "download", args.model, *(["--revision", args.revision] if args.revision else [])]
        try:
            subprocess.run(cmd, check=True, env=dict(os.environ, HF_HOME=hf_home))
        except FileNotFoundError:
            raise SystemExit("`hf` isn't on PATH; log in with a login shell (ssh json-spark-2.local)")
        except subprocess.CalledProcessError as e:
            raise SystemExit(f"download failed (exit {e.returncode})")

    served_name = next((vllm_args[i + 1] for i, a in enumerate(vllm_args[:-1]) if a == "--served-model-name"), args.model)
    slug = re.sub(r"[^a-z0-9.-]+", "-", args.model.rstrip("/").split("/")[-1].lower()).strip("-")
    name = f"spark-{slug}-{port}"
    compile_cache = os.path.expandvars(cluster.compile_cache)
    os.makedirs(f"{compile_cache}/flashinfer", exist_ok=True)
    if _docker_out("ps", "-aq", "--filter", f"name=^{name}$"):
        subprocess.run(["docker", "rm", "-f", name], check=True, capture_output=True)

    mem_s = f"{mem:g}"
    docker = docker_base(cluster, name, served_name, port, mem_s)
    docker += ["--label", f"{USER_LABEL}={os.environ.get('SUDO_USER') or os.environ.get('USER', '')}"]
    # A local path is mounted at the same place inside the container.
    if Path(args.model).exists():
        local = str(Path(args.model).resolve())
        docker += ["-v", f"{local}:{local}:ro"]
    serve_cmd = [
        "vllm", "serve", args.model, "--host", "0.0.0.0", "--port", str(port),
        *(["--revision", args.revision] if args.revision else []),
        *([] if in_args else ["--gpu-memory-utilization", mem_s]),
        *vllm_args,
    ]  # fmt: skip
    print(f"[spark-serve] starting {name}: {served_name} on :{port} with {mem_s} of the memory", flush=True)
    subprocess.run(
        [*docker, "--entrypoint", "", args.image, *serve_cmd], check=True, stdout=subprocess.DEVNULL,
        env=dict(os.environ, VLLM_API_KEY=key),
    )  # fmt: skip

    if args.no_wait:
        print(f"[spark-serve] follow it with: docker logs -f {name}")
        return
    print(f"[spark-serve] waiting for the API (Ctrl-C stops waiting, not the model; docker logs -f {name})", flush=True)
    deadline, last = time.time() + READY_TIMEOUT_S, ""
    try:
        while time.time() < deadline:
            if served_name in _served(port, key):
                host = socket.gethostname()
                print(f"[spark-serve] {served_name} is up: http://{host}.local:{port}/v1 (key: {cluster.api_key_file})")
                return
            if _docker_out("inspect", "-f", "{{.State.Running}}", name) != "true":
                subprocess.run(["docker", "logs", "--tail", "40", name])
                subprocess.run(["docker", "rm", "-f", name], capture_output=True)
                raise SystemExit(f"[spark-serve] {name} exited before serving; its last log lines are above")
            line = subprocess.run(["docker", "logs", "--tail", "1", name], capture_output=True, text=True)
            line = (line.stdout or line.stderr).strip()[-160:]
            if line and line != last:
                print(f"  {line}", flush=True)
                last = line
            time.sleep(10)
    except KeyboardInterrupt:
        print(f"\n[spark-serve] {name} keeps starting; docker logs -f {name}")
        return
    raise SystemExit(f"[spark-serve] not serving after {READY_TIMEOUT_S // 60} minutes; docker logs {name}")


def stop(argv: list[str]) -> None:
    cluster = _cluster()
    p = argparse.ArgumentParser(prog="spark-stop", description="Stop models; with no arguments, list what's running.")
    p.add_argument("which", nargs="*", help="a port, a container name or (part of) a model id")
    p.add_argument("--all", action="store_true", help="stop every model")
    args = p.parse_args(argv)

    rows = running(cluster)
    if args.all:
        targets = [r for r in rows if not r["unit"]]
        for r in rows:
            if r["unit"]:
                print(f"[spark-stop] leaving {r['model']} on :{r['port']}: it's {r['unit']} (sudo systemctl stop {r['unit']})")
    elif not args.which:
        print_running(rows)
        return
    else:
        targets = []
        for w in args.which:
            hits = [r for r in rows if str(r["port"]) == w or r["name"] == w or r["model"] == w]
            hits = hits or [r for r in rows if w.lower() in r["model"].lower()]
            if len(hits) != 1:
                print_running(rows)
                raise SystemExit(f"\n'{w}' matches {len(hits)} models; use the port")
            targets += hits
    if managed := [r for r in targets if r["unit"]]:
        units = " ".join(r["unit"] for r in managed)
        raise SystemExit(f"[spark-stop] {', '.join(r['model'] for r in managed)} runs as a systemd service (lucifera spark/); "
                         f"stop it with: sudo systemctl stop {units}  (or take it out of lucifera's spark/services.toml)")
    for r in targets:
        print(f"[spark-stop] stopping {r['model']} on :{r['port']} ({r['name']})", flush=True)
        subprocess.run(["docker", "rm", "-f", r["name"]], check=True, stdout=subprocess.DEVNULL)
    if not targets:
        print("nothing running")


def main() -> None:
    if len(sys.argv) < 2 or sys.argv[1] not in ("serve", "stop"):
        raise SystemExit("usage: python -m json_inference.spark serve|stop ...")
    (serve if sys.argv[1] == "serve" else stop)(sys.argv[2:])


if __name__ == "__main__":
    main()
