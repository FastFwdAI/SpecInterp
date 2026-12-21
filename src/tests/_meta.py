"""Run metadata for the results json files (record which code produced a result): md5 of the code files under test,
/proc/loadavg (Linux) and the time.

Timing metadata: env_meta() (the switches of the code: SPECTREE_* / TRITON_* / CUDA_* / threads variables, torch
thread counts, CPU affinity), gpu_snapshot() (nvidia-smi: clocks,
temperature, power, persistence mode, driver; every compute process on every GPU) and foreign_gpu_procs() (compute
processes not of this process group, on any GPU) -- benches record them before / after every timed block and flag the
block when the host was not quiet."""
import hashlib
import os
import subprocess
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FILES = ("verifiers.py", "verifiers_gpu.py", "tilt_law_gpu.py", "tree.py", "lib/tilt_interp/tilt_law.py",
         "round_gpu.py", "baselines.py", "tilt_mcsd.py", "tilt_fused.py")
ENV_PREFIXES = ("SPECTREE_", "TRITON_", "CUDA_", "BENCH_", "OMP_", "MKL_", "OPENBLAS_", "PYTORCH_")
BROKEN_GPU = os.environ.get("SPECINTERP_IGNORE_GPU_UUID", "") or None   # optional: a GPU uuid prefix to ignore


def code_md5(extra=()):
    out = {}
    for f in FILES + tuple(extra):
        p = os.path.join(ROOT, f)
        if os.path.exists(p):
            out[f] = hashlib.md5(open(p, "rb").read()).hexdigest()
    return out


def loadavg():
    try:
        return open("/proc/loadavg").read().strip()
    except OSError:
        return ""


def load1():
    try:
        return float(loadavg().split()[0])
    except (IndexError, ValueError):
        return None


def meta(script=None):
    return dict(code_md5=code_md5(("tests/" + os.path.basename(script),) if script else ()), load=loadavg(),
                time=time.strftime("%F %T"))


def env_meta():
    """the environment switches, thread counts and CPU affinity of this process."""
    out = dict(env={k: v for k, v in sorted(os.environ.items()) if k.startswith(ENV_PREFIXES)})
    try:
        import torch  # noqa: PLC0415
        out.update(torch=torch.__version__, torch_threads=torch.get_num_threads(),
                   torch_interop_threads=torch.get_num_interop_threads())
        if torch.cuda.is_available():
            out.update(cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(0))
    except Exception as e:                                   # noqa: BLE001
        out["torch_error"] = repr(e)
    try:
        out["affinity"] = sorted(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        out["affinity"] = None
    out["cpu_count"] = os.cpu_count()
    return out


def _smi(args):
    try:
        return subprocess.run(["nvidia-smi"] + args, capture_output=True, text=True, timeout=20).stdout.strip()
    except Exception as e:                                   # noqa: BLE001
        return f"error {e!r}"


def gpu_snapshot():
    """nvidia-smi state of every GPU (index, uuid, clocks, temperature, power, pstate, persistence, driver) and every
    compute process."""
    q = ("index,uuid,utilization.gpu,memory.used,clocks.sm,clocks.mem,clocks.max.sm,temperature.gpu,power.draw,"
         "pstate,persistence_mode,driver_version,clocks_throttle_reasons.active")
    return dict(time=time.strftime("%F %T"), load=loadavg(),
                gpus=_smi([f"--query-gpu={q}", "--format=csv,noheader"]).splitlines(),
                apps=_smi(["--query-compute-apps=gpu_uuid,pid,used_memory,process_name", "--format=csv,noheader"])
                .splitlines())


def foreign_gpu_procs():
    """compute processes on any GPU (except the broken one) that are not this process: [(uuid, pid, name)]."""
    me = os.getpid()
    out = []
    for line in _smi(["--query-compute-apps=gpu_uuid,pid,process_name", "--format=csv,noheader"]).splitlines():
        f = [x.strip() for x in line.split(",")]
        if len(f) < 3 or (BROKEN_GPU and f[0].startswith(BROKEN_GPU)) or not f[1].isdigit():
            continue
        if int(f[1]) != me:
            out.append((f[0], int(f[1]), f[2]))
    return out
