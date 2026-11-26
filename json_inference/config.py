"""Cluster and model definitions (cluster.toml, models/*.toml).

INFERENCE_CLUSTER=<name> picks cluster-<name>.toml instead of cluster.toml,
e.g. `spark-2` for json-spark-2 on its own (no worker, no QSFP link).
"""

import os
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = REPO_ROOT / "models"
RESULTS_DIR = REPO_ROOT / "results"


@dataclass(frozen=True)
class Node:
    name: str
    ssh: str
    cx7_ip: str


@dataclass(frozen=True)
class Cluster:
    name: str
    user: str
    head: Node
    worker: Node | None
    cx7_netdev: str
    cx7_ibdev: str
    cx7_gid_index: int
    # Host paths mounted into the vLLM containers. `$HOME` expands on the Spark.
    hf_home: str
    compile_cache: str
    # When set, vLLM requires this key (file on the head) and clients send it.
    api_key_file: str | None
    # spark-serve's defaults (cluster-spark-2.toml [serve]).
    serve: dict = field(repr=False)

    @property
    def all_nodes(self) -> list[Node]:
        return [self.head] + ([self.worker] if self.worker else [])

    def nodes(self, count: int) -> list[Node]:
        if count > len(self.all_nodes):
            raise SystemExit(f"cluster '{self.name}' has {len(self.all_nodes)} node(s); this model needs {count}")
        return self.all_nodes[:count]

    def template_vars(self) -> dict[str, str]:
        v = {
            "user": self.user,
            "head.name": self.head.name,
            "head.ssh": self.head.ssh,
            "head.cx7_ip": self.head.cx7_ip,
            "cx7.netdev": self.cx7_netdev,
            "cx7.ibdev": self.cx7_ibdev,
            "cx7.gid_index": str(self.cx7_gid_index),
        }
        if self.worker:
            v |= {"worker.name": self.worker.name, "worker.ssh": self.worker.ssh, "worker.cx7_ip": self.worker.cx7_ip}
        return v


@dataclass(frozen=True)
class Model:
    name: str
    path: Path
    description: str
    engine: str
    nodes: int
    port: int
    served_name: str
    raw: dict = field(repr=False)

    @property
    def vllm(self) -> dict:
        return self.raw.get("vllm", {})

    @property
    def launcher(self) -> dict:
        return self.raw.get("launcher", {})

    @property
    def prefill_tokens(self) -> list[int]:
        return self.raw.get("bench", {}).get("prefill_tokens", [2048, 8192])


def cluster_file() -> Path:
    name = os.environ.get("INFERENCE_CLUSTER", "")
    path = REPO_ROOT / (f"cluster-{name}.toml" if name else "cluster.toml")
    if not path.exists():
        raise SystemExit(f"INFERENCE_CLUSTER={name}: no {path.name}")
    return path


def load_cluster() -> Cluster:
    path = cluster_file()
    data = tomllib.loads(path.read_text())
    node = lambda d: Node(d["name"], d["ssh"], d.get("cx7_ip", ""))  # noqa: E731
    cx7 = data.get("cx7", {})
    return Cluster(
        name=path.stem,
        user=data["user"],
        head=node(data["head"]),
        worker=node(data["worker"]) if "worker" in data else None,
        cx7_netdev=cx7.get("netdev", ""),
        cx7_ibdev=cx7.get("ibdev", ""),
        cx7_gid_index=cx7.get("gid_index", 0),
        hf_home=data.get("hf_home", "$HOME/.cache/huggingface"),
        compile_cache=data.get("compile_cache", "$HOME/.cache/json-inference-compile"),
        api_key_file=data.get("api_key_file"),
        serve=data.get("serve", {}),
    )


def load_model(name: str) -> Model:
    path = MODELS_DIR / f"{name}.toml"
    if not path.exists():
        known = ", ".join(m.name for m in list_models())
        raise SystemExit(f"unknown model '{name}' (known: {known})")
    raw = tomllib.loads(path.read_text())
    engine = raw["engine"]
    if engine not in ("vllm", "launcher"):
        raise SystemExit(f"{path}: unknown engine '{engine}'")
    nodes = raw.get("nodes", 1)
    if nodes not in (1, 2):
        raise SystemExit(f"{path}: nodes must be 1 or 2")
    return Model(
        name=name,
        path=path,
        description=raw.get("description", ""),
        engine=engine,
        nodes=nodes,
        port=raw.get("port", 8000),
        # vLLM models are served under their definition name, so clients and
        # benchmark results use the same id regardless of the HF repo.
        served_name=raw.get("served_name", name),
        raw=raw,
    )


def list_models() -> list[Model]:
    return [load_model(p.stem) for p in sorted(MODELS_DIR.glob("*.toml"))]


def api_headers() -> dict[str, str]:
    """Content-Type plus, on a cluster with an API key, its Authorization
    (the CLI puts the key in INFERENCE_API_KEY before benchmarking)."""
    key = os.environ.get("INFERENCE_API_KEY")
    return {"Content-Type": "application/json", **({"Authorization": f"Bearer {key}"} if key else {})}


def render(value: str, cluster: Cluster) -> str:
    for key, sub in cluster.template_vars().items():
        value = value.replace("{" + key + "}", sub)
    return value
