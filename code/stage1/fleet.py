#!/usr/bin/env python3
"""Stage I batch scheduler: launches case_worker.py for each job in queue.json.

The default GPU set is 0-3.
"""
from __future__ import annotations

# Paper mapping: Stage I - Sec. 3.3 multi-GPU batch scheduler over code/stage1/queue.json (launches case_worker.py per job). Upstream file: code/stage1/t227u_fleet.py.
import json, os, signal, subprocess, time
from pathlib import Path

EXP = Path(os.environ["SEGVOT_ROOT"]) if "SEGVOT_ROOT" in os.environ else Path(__file__).resolve().parents[2]
# Same default output root as case_worker.py (ROOT), so the scheduler sees finished cases.
ROOT = Path(os.environ["SEGVOT_STAGE1_OUT"]) if os.environ.get("SEGVOT_STAGE1_OUT") else (EXP / "outputs" / "stage1_new_mbz3_with_tta")
CODE = EXP / "code" / "stage1"
LOGS = EXP / "logs"
WORKER = CODE / "case_worker.py"
QUEUE = CODE / "queue.json"
STATUS = EXP / "STATUS.json"
PY = os.environ.get("SEGVOT_PYTHON", os.environ.get("PYTHON", "python"))
METHOD = "new_mbz3"
ALLOWED = {0, 1, 2, 3}
FORBIDDEN = {4, 5, 6, 7}
TARGET = {0: 3, 1: 3, 2: 3, 3: 3}
MEAN_JOB_S = 679.3
SLEEP = 8


def now():
    return time.strftime("%Y-%m-%dT%H:%M:%S+08:00")


def log(msg):
    line = f"{now()} {msg}"
    print(line, flush=True)
    LOGS.mkdir(parents=True, exist_ok=True)
    with (LOGS / "fleet.log").open("a") as f:
        f.write(line + "\n")


def atomic_write_json(path: Path, obj):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, default=str) + "\n")
    tmp.replace(path)


def gpu_table():
    p = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,memory.total,memory.used,memory.free,utilization.gpu",
         "--format=csv,noheader,nounits"],
        capture_output=True, text=True, timeout=30,
    )
    tab = {}
    for line in p.stdout.splitlines():
        parts = [x.strip() for x in line.split(",")]
        if len(parts) < 5:
            continue
        i = int(parts[0])
        tab[i] = {"index": i, "mem_total": int(float(parts[1])), "mem_used": int(float(parts[2])),
                  "mem_free": int(float(parts[3])), "util": int(float(parts[4]))}
    return tab


def compute_apps():
    p = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=pid,process_name,used_gpu_memory,gpu_bus_id",
         "--format=csv,noheader,nounits"],
        capture_output=True, text=True, timeout=30,
    )
    r = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,gpu_bus_id", "--format=csv,noheader"],
        capture_output=True, text=True, timeout=30,
    )
    bus_to_idx = {}
    for line in r.stdout.splitlines():
        parts = [x.strip() for x in line.split(",")]
        if len(parts) >= 2:
            bus_to_idx[parts[1]] = int(parts[0])
    apps = []
    for line in p.stdout.splitlines():
        parts = [x.strip() for x in line.split(",")]
        if len(parts) < 4:
            continue
        try:
            pid = int(parts[0])
        except ValueError:
            continue
        mib = int(float(parts[2])) if parts[2] and parts[2] != "[N/A]" else 0
        bus = parts[3]
        gpu = bus_to_idx.get(bus)
        apps.append({"pid": pid, "name": parts[1], "mib": mib, "gpu": gpu, "bus": bus})
    return apps


def is_valid_score(path: Path) -> bool:
    if not path.is_file() or path.stat().st_size <= 0:
        return False
    try:
        d = json.loads(path.read_text())
    except Exception:
        return False
    if d.get("status") != "ok":
        return False
    return all(k in d and d[k] is not None for k in ("ge1_dice", "ge2_dice", "ge3_dice", "ge4_dice"))


def job_done(job) -> bool:
    if job["kind"] == "abdomen":
        return is_valid_score(ROOT / METHOD / "cases" / job["case_id"] / "score.json")
    ids = job.get("csv_case_ids") or []
    return bool(ids) and all(is_valid_score(ROOT / METHOD / "cases" / cid / "score.json") for cid in ids)


def job_tag(job) -> str:
    return job["case_id"] if job["kind"] == "abdomen" else job["vol"]


class Fleet:
    def __init__(self):
        self.jobs = {}
        self.target = dict(TARGET)
        self.foreign = {}
        self.finished_elapsed = []
        self.retry = {}
        self.stop = False
        signal.signal(signal.SIGTERM, self._stop)
        signal.signal(signal.SIGINT, self._stop)
        LOGS.mkdir(parents=True, exist_ok=True)
        (ROOT / METHOD / "logs").mkdir(parents=True, exist_ok=True)
        (ROOT / METHOD / "cases").mkdir(parents=True, exist_ok=True)
        (ROOT / METHOD / "volumes").mkdir(parents=True, exist_ok=True)
        (LOGS / "fleet.pid").write_text(str(os.getpid()) + "\n")

    def _stop(self, *a):
        self.stop = True
        log("STOP_SIGNAL")

    def load_pending(self):
        q = json.loads(QUEUE.read_text())
        pending = []
        inflight = set(job_tag(rec["job"]) for rec in self.jobs.values())
        for job in q["jobs"]:
            tag = job_tag(job)
            if tag in inflight:
                continue
            if job_done(job):
                continue
            pending.append(job)
        return q, pending

    def card_usable(self, gpu, apps):
        if gpu in FORBIDDEN or gpu not in ALLOWED:
            return False
        ours = {j["pid"] for j in self.jobs.values()} | {os.getpid()}
        foreigners = [a for a in apps if a.get("gpu") == gpu and a.get("pid") and a["pid"] not in ours]
        if foreigners:
            if not self.foreign.get(gpu):
                log(f"FOREIGN on GPU{gpu}: {foreigners}; leaving this card unused")
            self.foreign[gpu] = True
            return False
        self.foreign[gpu] = False
        return True

    def slots_free(self, gpu, apps):
        if not self.card_usable(gpu, apps):
            return 0
        running = sum(1 for j in self.jobs.values() if j["gpu"] == gpu)
        return max(0, int(self.target.get(gpu, 0)) - running)

    def launch_one(self, gpu, job):
        if gpu in FORBIDDEN or gpu not in ALLOWED:
            log(f"REFUSE launch on GPU{gpu}")
            return None
        tag = job_tag(job)
        logdir = ROOT / METHOD / "logs"
        logdir.mkdir(parents=True, exist_ok=True)
        if job["kind"] == "abdomen":
            args = [PY, "-u", str(WORKER), "--method", METHOD, "--case-id", job["case_id"],
                    "--gpu", "0", "--physical-gpu", str(gpu)]
        else:
            args = [PY, "-u", str(WORKER), "--method", METHOD, "--mmwhs-vol", job["vol"],
                    "--gpu", "0", "--physical-gpu", str(gpu)]
        logp = logdir / f"{tag}.log"
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(gpu)
        env["nnUNet_compile"] = "false"
        env["PYTHONUNBUFFERED"] = "1"
        lf = open(logp, "a")
        lf.write(f"\n===== START {now()} method={METHOD} job={tag} phys={gpu} =====\n")
        lf.flush()
        proc = subprocess.Popen(args, stdout=lf, stderr=subprocess.STDOUT, env=env, cwd=str(EXP))
        rec = {"pid": proc.pid, "gpu": gpu, "job": job, "tag": tag, "proc": proc, "log": str(logp),
               "lf": lf, "t0": time.time()}
        self.jobs[proc.pid] = rec
        log(f"LAUNCH pid={proc.pid} GPU{gpu} {METHOD} {tag}")
        return rec

    def reap(self):
        done = []
        for pid, rec in list(self.jobs.items()):
            ret = rec["proc"].poll()
            if ret is None:
                continue
            try:
                rec["lf"].close()
            except Exception:
                pass
            elapsed = time.time() - rec["t0"]
            ok = job_done(rec["job"])
            tag = rec["tag"]
            gpu = rec["gpu"]
            log(f"REAP pid={pid} GPU{gpu} {tag} rc={ret} ok={ok} elapsed={elapsed:.1f}s")
            if ok:
                self.finished_elapsed.append(elapsed)
            elif ret == 99:
                self.target[gpu] = max(1, self.target.get(gpu, 1) - 1)
                log(f"OOM drop target GPU{gpu} -> {self.target[gpu]}")
                self.retry[tag] = self.retry.get(tag, 0) + 1
            else:
                self.retry[tag] = self.retry.get(tag, 0) + 1
                log(f"WILL_RETRY {tag} attempt={self.retry[tag]} rc={ret}")
            done.append(pid)
        for pid in done:
            self.jobs.pop(pid, None)

    def write_status(self, gtab, pending_n):
        n_fin = len(self.finished_elapsed)
        mean_s = (sum(self.finished_elapsed) / n_fin) if n_fin >= 5 else MEAN_JOB_S
        slots = sum(self.target.get(g, 0) for g in ALLOWED if not self.foreign.get(g))
        eta_s = pending_n * mean_s / max(slots, 1)
        obj = {
            "updated": now(),
            "method": METHOD,
            "pid": os.getpid(),
            "running": {str(pid): {"gpu": r["gpu"], "tag": r["tag"], "elapsed_s": round(time.time()-r["t0"], 1)}
                        for pid, r in self.jobs.items()},
            "n_running": len(self.jobs),
            "n_finished_jobs_timed": n_fin,
            "pending_jobs": pending_n,
            "mean_job_s": round(mean_s, 1),
            "slots": slots,
            "target_per_gpu": {str(k): v for k, v in self.target.items()},
            "foreign": {str(k): v for k, v in self.foreign.items()},
            "eta_hours": round(eta_s / 3600.0, 2),
            "eta_finish": time.strftime("%Y-%m-%dT%H:%M:%S+08:00", time.localtime(time.time() + eta_s)),
            "gpu": gtab,
            "allowed_gpus": sorted(ALLOWED),
            "forbidden_gpus": sorted(FORBIDDEN),
            "out": str(ROOT / METHOD),
        }
        atomic_write_json(STATUS, obj)

    def loop(self):
        log(f"WATCHER_START pid={os.getpid()} allowed={sorted(ALLOWED)} target={self.target} worker={WORKER}")
        if not WORKER.is_file():
            raise SystemExit(f"missing worker {WORKER}")
        if not QUEUE.is_file():
            raise SystemExit(f"missing queue {QUEUE}")
        while not self.stop:
            self.reap()
            gtab = gpu_table()
            apps = compute_apps()
            _, pending = self.load_pending()
            for gpu in sorted(ALLOWED):
                nfree = self.slots_free(gpu, apps)
                while nfree > 0 and pending:
                    job = pending.pop(0)
                    if job_done(job):
                        continue
                    if self.retry.get(job_tag(job), 0) > 2:
                        log(f"SKIP_MAX_RETRY {job_tag(job)}")
                        continue
                    rec = self.launch_one(gpu, job)
                    if rec is None:
                        pending.insert(0, job)
                        break
                    nfree -= 1
            _, pending2 = self.load_pending()
            self.write_status(gtab, len(pending2))
            if not self.jobs and not pending2:
                log("ALL_DONE")
                self.write_status(gtab, 0)
                break
            time.sleep(SLEEP)
        log("WATCHER_EXIT")


if __name__ == "__main__":
    os.environ.pop("CUDA_VISIBLE_DEVICES", None)
    Fleet().loop()
