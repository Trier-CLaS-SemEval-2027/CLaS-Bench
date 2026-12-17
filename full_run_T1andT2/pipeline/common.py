"""Shared helpers: config, pairs, job directories, atomic locks and writes."""

import copy
import json
import os
import random
import socket
import sys
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
HOST = socket.gethostname()


# --------------------------------------------------------------------------- #
# config
# --------------------------------------------------------------------------- #
def _merge(base, over):
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            _merge(base[k], v)
        else:
            base[k] = v
    return base


def load_config(profile: str, path: Path = ROOT / "config.yaml") -> dict:
    raw = yaml.safe_load(path.read_text())
    cfg = copy.deepcopy({k: v for k, v in raw.items() if k != "profiles"})
    if profile not in raw["profiles"]:
        raise SystemExit(f"unknown profile {profile}; have {list(raw['profiles'])}")
    _merge(cfg, raw["profiles"][profile] or {})
    cfg["profile"] = profile
    act = cfg.get("active_models")
    if act:
        cfg["models"] = {k: v for k, v in cfg["models"].items() if k in act}
    for m in cfg["models"].values():
        ls = m.get("layers")
        if ls == "all":
            ls = list(range(m["num_layers"]))
        m["layers"] = ls if ls else [m["layer"]]
    cfg["run_dir"] = ROOT / cfg["paths"]["runs"] / profile
    for k in ("clas_bench", "official", "questions"):
        cfg["paths"][k] = ROOT / cfg["paths"][k]
    sys.path.insert(0, str(cfg["paths"]["official"]))
    return cfg


def official():
    """The organisers' clas package (languages, io_utils)."""
    from clas import languages as L  # noqa: E402
    return L


def all_pairs(cfg) -> dict:
    L = official()
    out = {t: L.pairs(t) for t in cfg["tasks"]}
    for t, ps in out.items():
        assert len(ps) == cfg["expected_pairs"][t], (t, len(ps))
        assert all(s != g for s, g in ps), t
    assert sum(len(p) for p in out.values()) == sum(cfg["expected_pairs"][t] for t in cfg["tasks"]) == 190
    return out


def languages_needed(cfg) -> list:
    return sorted({x for ps in all_pairs(cfg).values() for p in ps for x in p})


def vector_path(d: Path, lang: str, tag: str) -> Path:
    return Path(d) / f"vector.{lang}.{tag}"


def steering_dir(cfg, mkey: str) -> Path:
    """The model's own steering_dir if it holds every centroid, else identify's out_dir."""
    m = cfg["models"][mkey]
    base = ROOT / m["steering_dir"]
    langs = languages_needed(cfg)
    if all(vector_path(base, l, m["vector_tag"]).exists() for l in langs):
        return base
    out = cfg["identify"].get("out_dir")
    return ROOT / out.format(tag=m["vector_tag"]) if out else base


def missing_vectors(cfg, mkey: str) -> list:
    m = cfg["models"][mkey]
    d = steering_dir(cfg, mkey)
    return [l for l in languages_needed(cfg) if not vector_path(d, l, m["vector_tag"]).exists()]


# --------------------------------------------------------------------------- #
# questions
# --------------------------------------------------------------------------- #
def select_indices(total: int, k: int) -> list:
    """k >= 7: students' stratified sample (7 topic blocks of 10, seed 42); else first k."""
    if k >= total:
        return list(range(total))
    if k < 7:
        return list(range(k))
    from sklearn.model_selection import train_test_split
    idx = list(range(total))
    sel, _ = train_test_split(idx, train_size=k, stratify=[i // 10 for i in idx], random_state=42)
    return sorted(sel)


def load_questions(cfg, lang: str) -> list:
    """[(question_idx, question)] for one language, same indices for every language."""
    lines = [l.strip() for l in (cfg["paths"]["questions"] / f"{lang}.txt").read_text("utf-8").splitlines() if l.strip()]
    return [(i, lines[i]) for i in select_indices(len(lines), cfg["generation"]["n_questions"])]


# --------------------------------------------------------------------------- #
# jobs
# --------------------------------------------------------------------------- #
def gen_dir(cfg, mkey, task, src, tgt, layer) -> Path:
    m = cfg["models"][mkey]
    return cfg["run_dir"] / "gen" / mkey / task / f"L{layer}_a{m['alpha']:g}" / f"{src}_to_{tgt}"


def layer_rank(layer: int) -> int:
    """Run every 4th layer first (4, 8, 12, ...), then the rest, so a coarse sweep lands early."""
    return 0 if layer % 4 == 0 else 1


def gen_jobs(cfg, mkey) -> list:
    return [dict(model=mkey, task=t, src=s, tgt=g, layer=L, dir=gen_dir(cfg, mkey, t, s, g, L))
            for L in cfg["models"][mkey]["layers"] for t, ps in all_pairs(cfg).items() for s, g in ps]


def ordered(jobs) -> list:
    """Shuffled per worker, but coarse layers first and lower layers before higher ones."""
    return sorted(shuffled(jobs), key=lambda j: (layer_rank(j["layer"]), j["layer"]))


def result_file(job) -> Path:
    return job["dir"] / f"{job['src']}_to_{job['tgt']}.json"


def score_file(job) -> Path:
    return job["dir"] / "score" / "scores.json"


def pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def try_lock(lock: Path) -> bool:
    """Atomic claim with O_CREAT|O_EXCL. A lock left by a dead PID on this host is taken over."""
    lock.parent.mkdir(parents=True, exist_ok=True)
    for _ in range(2):
        try:
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
            os.write(fd, json.dumps({"pid": os.getpid(), "host": HOST, "t": time.time()}).encode())
            os.close(fd)
            return True
        except FileExistsError:
            try:
                info = json.loads(lock.read_text() or "{}")
            except (OSError, ValueError):
                # a lock being written right now; leave it unless it is old and empty
                if time.time() - lock.stat().st_mtime < 60:
                    return False
                info = {}
            if info.get("host", HOST) == HOST and not pid_alive(int(info.get("pid", -1))):
                stale = lock.with_name(lock.name + f".stale.{os.getpid()}")
                try:
                    os.rename(lock, stale)  # only one taker wins the rename
                    stale.unlink()
                    print(f"took over stale lock {lock} (pid {info.get('pid')} dead)", flush=True)
                    continue
                except FileNotFoundError:
                    return False
            return False
    return False


def lock_state(lock: Path):
    """None | 'running' | 'stale'."""
    if not lock.exists():
        return None
    try:
        info = json.loads(lock.read_text() or "{}")
        return "running" if pid_alive(int(info["pid"])) else "stale"
    except Exception:
        return "running"


def unlock(lock: Path):
    try:
        lock.unlink()
    except FileNotFoundError:
        pass


def atomic_write_json(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def append_jsonl(path: Path, rows: list):
    with open(path, "a", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def read_jsonl(path: Path) -> list:
    """Rows of a partial file; a torn last line (killed mid-write) is dropped."""
    if not path.exists():
        return []
    rows = []
    for line in path.read_text("utf-8").splitlines():
        try:
            rows.append(json.loads(line))
        except ValueError:
            pass
    return rows


def log_timing(cfg, **kw):
    kw.update(t=time.time(), host=HOST, pid=os.getpid(), gpu=os.environ.get("CUDA_VISIBLE_DEVICES"))
    cfg["run_dir"].mkdir(parents=True, exist_ok=True)
    append_jsonl(cfg["run_dir"] / "timings.jsonl", [kw])


def shuffled(xs, seed=None):
    xs = list(xs)
    random.Random(seed if seed is not None else os.getpid()).shuffle(xs)
    return xs


def gpu_dtype() -> str:
    import torch
    return "bfloat16" if torch.cuda.get_device_capability(0)[0] >= 8 else "float16"
