"""Stage B Orchestrator: NVIDIA NIM (moonshotai/kimi-k3.1-pro) + 5 Local Robotics Services.

Requires repo files in the same directory:
  - configs/play_molmospaces_stage_b.yaml
  - servers/molmo_server.py
  - servers/nim_rats_proxy.py

Kaggle Notebook Requirements:
  - Accelerator: GPU T4 x2 | Internet: On
  - Secrets: HF_TOKEN and NVIDIA_API_KEY enabled
  - Optional: set PREBUILT_VENVS_DIR to a Kaggle Dataset containing prebuilt *_venv.tar.gz archives.
"""

import os
import shutil
import socket
import subprocess
import tarfile
import time
from pathlib import Path
from typing import IO

import requests

REPO_ROOT = Path(__file__).resolve().parent
RATS_DIR = Path("/tmp/RATs")
OUT_DIR = Path("/tmp/rats_play_cloud")
PERSIST_DIR = Path("/kaggle/working/rats_outputs")

NUM_ITERATIONS = int(os.environ.get("RATS_NUM_ITERATIONS", "3"))
RESUME_FROM_DIR = os.environ.get("RATS_RESUME_FROM_DIR", "").strip()
PREBUILT_VENVS_DIR = os.environ.get("PREBUILT_VENVS_DIR", "").strip()
NIM_MODEL = os.environ.get("NIM_MODEL", "moonshotai/kimi-k3.1-pro")
NIM_FALLBACK_MODELS = [
    m.strip()
    for m in os.environ.get(
        "NIM_FALLBACK_MODELS",
        "nvidia/nemotron-3.5-super-vl-120b-a12b,qwen/qwen4-35b-a3b,thinkingmachines/inkling-2-small,thinkingmachines/inkling-2-mini",
    ).split(",")
    if m.strip()
]
NIM_API_URL = "https://integrate.api.nvidia.com/v1/chat/completions"

PINNED_SUBMODULES = {
    "rats/third_party/contact_graspnet_pytorch": "8cd98632047e418dc938fc80add258a1ca15f9a9",
    "rats/third_party/sam3": "6fe87d64a5beb9084923d7a9e002741178635b09",
}

SAM3_FP16_TARGETS = [
    "rats/third_party/sam3/sam3/model/sam3_tracking_predictor.py",
    "rats/third_party/sam3/sam3/model/sam3_video_inference.py",
    "rats/serving/launch_sam3_server.py",
]


class ServiceManager:
    """Tracks spawned service daemons and guarantees clean teardown."""

    def __init__(self) -> None:
        self._procs: list[tuple[str, subprocess.Popen]] = []
        self._logs: list[IO[str]] = []

    def start(
        self,
        name: str,
        cmd: list[str],
        port: int,
        timeout_s: int,
        log_path: Path,
        env: dict[str, str],
        cwd: Path | None = None,
    ) -> None:
        if port_open(port):
            print(f"[OK] {name} already listening on :{port}", flush=True)
            return
        log_file = open(log_path, "w")
        self._logs.append(log_file)
        proc = subprocess.Popen(
            cmd,
            cwd=str(cwd) if cwd else None,
            env=env,
            stdout=log_file,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        self._procs.append((name, proc))
        wait_port(port, name, timeout_s, log_path, proc)

    def shutdown_all(self) -> None:
        for name, proc in reversed(self._procs):
            if proc.poll() is None:
                print(f"[Teardown] Stopping {name} (pid={proc.pid})...", flush=True)
                proc.terminate()
        for name, proc in reversed(self._procs):
            if proc.poll() is None:
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    print(f"[Teardown] Force-killing {name} (pid={proc.pid})", flush=True)
                    proc.kill()
                    proc.wait(timeout=5)
        for log_file in self._logs:
            try:
                log_file.close()
            except OSError:
                pass
        self._procs.clear()
        self._logs.clear()


def configure_caches() -> None:
    for key, path_str in [
        ("UV_CACHE_DIR", "/tmp/uv-cache"),
        ("PIP_CACHE_DIR", "/tmp/pip-cache"),
        ("HF_HOME", "/tmp/hf-cache"),
        ("MLSPACES_CACHE_DIR", "/tmp/molmospaces-cache"),
        ("MLSPACES_ASSETS_DIR", "/tmp/molmospaces-assets"),
        ("TMPDIR", "/tmp"),
    ]:
        os.environ[key] = path_str
        Path(path_str).mkdir(parents=True, exist_ok=True)
    os.environ["MPLBACKEND"] = "Agg"


def load_secret(name: str) -> str:
    val = os.environ.get(name, "").strip()
    if val:
        return val
    from kaggle_secrets import UserSecretsClient

    val = (UserSecretsClient().get_secret(name) or "").strip()
    if not val:
        raise RuntimeError(f"Required secret '{name}' is missing. Enable it in Kaggle Add-ons -> Secrets.")
    return val


def port_open(port: int) -> bool:
    with socket.socket() as sock:
        sock.settimeout(0.5)
        return sock.connect_ex(("127.0.0.1", port)) == 0


def wait_port(port: int, name: str, timeout_s: int, log_path: Path, proc: subprocess.Popen) -> None:
    for _ in range(timeout_s):
        if port_open(port):
            print(f"[OK] {name} ready on :{port}", flush=True)
            return
        if proc.poll() is not None:
            tail = log_path.read_text()[-1000:] if log_path.exists() else "no log"
            raise RuntimeError(f"{name} exited early (code={proc.returncode}):\n{tail}")
        time.sleep(1)
    tail = log_path.read_text()[-1000:] if log_path.exists() else "no log"
    raise RuntimeError(f"{name} timed out on :{port} after {timeout_s}s:\n{tail}")


def print_smi(label: str) -> None:
    smi = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=index,name,memory.used,memory.total,utilization.gpu",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    ).strip()
    print(f"\n=== NVIDIA-SMI [{label}] ===\n{smi}\n", flush=True)


def restore_prebuilt_venvs() -> None:
    if not PREBUILT_VENVS_DIR:
        return
    src_dir = Path(PREBUILT_VENVS_DIR)
    if not src_dir.is_dir():
        raise RuntimeError(f"PREBUILT_VENVS_DIR does not exist: {src_dir}")
    for archive in sorted(src_dir.glob("*_venv.tar.gz")):
        target_name = archive.name.removesuffix(".tar.gz")
        target_dir = Path("/tmp") / target_name
        if not target_dir.exists():
            print(f"[Cache] Unpacking {archive.name} -> {target_dir}", flush=True)
            with tarfile.open(archive, "r:gz") as tf:
                tf.extractall("/tmp")


def setup_system_and_repos() -> None:
    subprocess.run("apt-get update -qq && apt-get install -y -qq libglu1-mesa", shell=True, check=True)
    if shutil.which("uv") is None:
        subprocess.run("pip install -q uv", shell=True, check=True)
    if not RATS_DIR.exists():
        subprocess.run(["git", "clone", "--depth", "1", "https://github.com/Playful-RATs/RATs", str(RATS_DIR)], check=True)
    subprocess.run(
        ["git", "-C", str(RATS_DIR), "submodule", "update", "--init", "--recursive", "--depth", "1", "rats/third_party/contact_graspnet_pytorch"],
        check=True,
    )
    subprocess.run(
        ["git", "-C", str(RATS_DIR), "submodule", "update", "--init", "--depth", "1", "rats/third_party/sam3"],
        check=True,
    )
    for sub_rel, expected_sha in PINNED_SUBMODULES.items():
        actual_sha = subprocess.check_output(
            ["git", "-C", str(RATS_DIR / sub_rel), "rev-parse", "HEAD"], text=True
        ).strip()
        if actual_sha != expected_sha:
            print(f"[WARN] Submodule {sub_rel} is at {actual_sha[:12]} (verified: {expected_sha[:12]})", flush=True)
    subprocess.run(["bash", str(RATS_DIR / "scripts/setup_molmospaces.sh")], cwd=str(RATS_DIR), check=True)


def patch_sam3_fp16() -> None:
    """Patch bfloat16 -> float16 for Turing T4 (sm_75) and fail loudly if files are missing."""
    patched = 0
    for rel in SAM3_FP16_TARGETS:
        path = RATS_DIR / rel
        if not path.exists():
            raise FileNotFoundError(f"Expected SAM3 FP16 patch target missing: {path}")
        txt = path.read_text()
        if "torch.bfloat16" in txt:
            path.write_text(txt.replace("torch.bfloat16", "torch.float16"))
            patched += 1
            print(f"[PATCHED] {rel}: torch.bfloat16 -> torch.float16", flush=True)
        elif "torch.float16" in txt:
            patched += 1
    if patched == 0:
        raise RuntimeError("SAM3 T4 FP16 patch matched 0 targets; upstream code may have changed.")


def ensure_venv(venv_dir: Path, python_version: str, packages: list[str], extra_args: list[str] | None = None) -> str:
    py_bin = venv_dir / "bin" / "python"
    if not py_bin.exists():
        subprocess.run(["uv", "venv", str(venv_dir), "--python", python_version], check=True)
    cmd = ["uv", "pip", "install", "--python", str(py_bin), "-q"]
    if extra_args:
        cmd.extend(extra_args)
    cmd.extend(packages)
    subprocess.run(cmd, check=True)
    return str(py_bin)


def bootstrap_molmospaces_assets(ms_py: str, ms_env: dict[str, str], min_scenes: int = 4) -> None:
    code = f"""
import json, logging
from pathlib import Path
from molmo_spaces.molmo_spaces_constants import get_resource_manager, get_scenes, resource_manager_log_level
from molmo_spaces.utils.lazy_loading_utils import install_scene_with_objects_and_grasps_from_path

resource_manager_log_level(logging.INFO)
mgr = get_resource_manager()
for group, source in [
    ("robots", "franka_droid"),
    ("grasps", "droid"),
    ("objects", "objathor_metadata"),
    ("objects", "thor"),
    ("scenes", "refs"),
    ("scenes", "ithor"),
]:
    mgr.install_all_for_source(group, source)

bfile = Path("/tmp/RATs/rats/benchmarks/molmospaces/capx_rats_play_disjoint_from_eval40/benchmark.json")
eps = json.loads(bfile.read_text())
eps = eps if isinstance(eps, list) else eps.get("episodes", [])
seen = []
for ep in eps:
    entry = get_scenes(ep["scene_dataset"], ep["data_split"])[ep["data_split"]].get(int(ep["house_index"]))
    sp = str(entry.get("ceiling") or entry.get("base")) if isinstance(entry, dict) else str(entry)
    if sp and sp not in seen:
        seen.append(sp)
    if len(seen) >= {int(min_scenes)}:
        break
for sp in seen:
    install_scene_with_objects_and_grasps_from_path(sp)
print("BOOTSTRAP_OK")
"""
    subprocess.run([ms_py, "-c", code], env=ms_env, check=True)


def select_live_nim_model(nvidia_api_key: str) -> str:
    """Probe NVIDIA NIM upfront (with retry + fallback) before booting local services."""
    candidates = [NIM_MODEL] + [m for m in NIM_FALLBACK_MODELS if m != NIM_MODEL]
    last_err = ""
    for candidate in candidates:
        for attempt in range(3):
            try:
                resp = requests.post(
                    NIM_API_URL,
                    headers={"Authorization": f"Bearer {nvidia_api_key}", "Content-Type": "application/json"},
                    json={"model": candidate, "messages": [{"role": "user", "content": "Reply with OK"}], "temperature": 0.0, "max_tokens": 256},
                    timeout=60,
                )
            except requests.RequestException as exc:
                wait_s = 4 * (2 ** attempt)
                print(f"[Health] NIM {candidate} network/timeout ({exc}); retrying in {wait_s}s...", flush=True)
                time.sleep(wait_s)
                last_err = f"{candidate}: {exc}"
                continue
            if resp.ok:
                msg = (resp.json().get("choices") or [{}])[0].get("message") or {}
                reply = (msg.get("content") or msg.get("reasoning_content") or "").strip()
                print(f"[Health] NVIDIA NIM live ({candidate}): {reply[:80]}", flush=True)
                return candidate
            if resp.status_code in (429, 500, 502, 503, 504):
                wait_s = 4 * (2 ** attempt)
                print(f"[Health] NIM {candidate} returned HTTP {resp.status_code}; retrying in {wait_s}s...", flush=True)
                time.sleep(wait_s)
                last_err = f"{candidate}: HTTP {resp.status_code} {resp.text[:200]}"
                continue
            last_err = f"{candidate}: HTTP {resp.status_code} {resp.text[:200]}"
            break
    raise RuntimeError(f"No NVIDIA NIM model responded cleanly: {last_err}")


def verify_services_ready() -> None:
    """Verify real HTTP liveness of all local services without synthetic/dummy payloads."""
    for name, url in [
        ("NIM Proxy", "http://127.0.0.1:8111/health"),
        ("Molmo-7B", "http://127.0.0.1:8122/health"),
        ("SAM3", "http://127.0.0.1:8114/openapi.json"),
        ("Contact-GraspNet", "http://127.0.0.1:8115/openapi.json"),
        ("PyRoKi IK", "http://127.0.0.1:8116/openapi.json"),
    ]:
        resp = requests.get(url, timeout=15)
        resp.raise_for_status()
        print(f"[Health] {name} HTTP {resp.status_code}", flush=True)

    if not port_open(9270):
        raise RuntimeError("MolmoSpaces bridge server is not listening on :9270")
    print("[Health] MolmoSpaces bridge TCP :9270 OK", flush=True)
    print_smi("All Services Ready")


def install_stage_b_config() -> Path:
    src_yaml = REPO_ROOT / "configs" / "play_molmospaces_stage_b.yaml"
    if not src_yaml.is_file():
        raise FileNotFoundError(f"Static Stage-B config not found: {src_yaml}")
    dst_yaml = RATS_DIR / "env_configs" / "molmospaces" / "play_molmospaces_stage_b.yaml"
    shutil.copy2(src_yaml, dst_yaml)
    return dst_yaml


def write_proxy_route_marker() -> None:
    """Write a comment-only .openrouterkey so RATs base_agent.py:425 routes to RATS_OPENROUTER_URL.

    In rats/agents/base_agent.py, _get_openrouter_key() skips lines starting with '#', returning "".
    When _get_openrouter_key() is empty AND .openrouterkey exists on disk, base_agent.py:425
    routes provider-prefixed models (hosted/...) to RATS_OPENROUTER_URL instead of openrouter.ai.
    """
    (RATS_DIR / ".openrouterkey").write_text(
        "# Comment-only marker for local proxy routing via RATS_OPENROUTER_URL (see base_agent.py:425)\n"
    )


def persist_outputs() -> None:
    PERSIST_DIR.mkdir(parents=True, exist_ok=True)
    for item in OUT_DIR.iterdir():
        if item.name == "agent_io":
            continue
        target = PERSIST_DIR / item.name
        if item.is_dir():
            shutil.copytree(item, target, dirs_exist_ok=True)
        else:
            shutil.copy2(item, target)
    print(f"[OK] Resume-ready outputs persisted to {PERSIST_DIR}", flush=True)


def main() -> None:
    configure_caches()
    hf_token = load_secret("HF_TOKEN")
    nvidia_api_key = load_secret("NVIDIA_API_KEY")
    active_nim_model = select_live_nim_model(nvidia_api_key)

    restore_prebuilt_venvs()
    setup_system_and_repos()
    patch_sam3_fp16()

    hf_py = ensure_venv(
        Path("/tmp/molmo_hf_venv"),
        "3.11",
        ["torch", "torchvision", "transformers==4.49.0", "bitsandbytes", "accelerate", "einops", "pillow", "fastapi", "uvicorn", "requests", "pyyaml"],
    )
    sam3_py = ensure_venv(
        Path("/tmp/sam3_venv"),
        "3.10",
        ["setuptools<81", "torch", "torchvision", "tyro", "fastapi", "uvicorn", "pydantic", "pillow", "numpy", "einops", "pycocotools", "psutil", "decord", "huggingface_hub", "-e", str(RATS_DIR / "rats/third_party/sam3")],
    )
    rats_py = ensure_venv(
        Path("/tmp/graspnet_venv"),
        "3.10",
        [
            "setuptools<81", "wheel", "torch", "numpy==1.26.4", "scipy", "pyyaml", "tyro", "fastapi", "uvicorn", "pydantic", "viser",
            "PyOpenGL==3.1.6", "opencv-python-headless<4.13", "pyrender", "networkx>=2.8", "pyzmq", "open3d", "matplotlib", "trimesh", "tqdm",
            "gymnasium>=0.29", "omegaconf", "rich", "imageio[ffmpeg]", "mediapy", "msgpack", "msgpack-numpy", "requests", "openai", "cloudpickle", "h5py",
            "robot-descriptions>=1.16.0", "yourdfpy>=0.0.56", "scikit-learn", "pyroki @ git+https://github.com/chungmin99/pyroki.git",
        ],
    )
    ensure_venv(
        Path("/tmp/graspnet_venv"),
        "3.10",
        ["-e", str(RATS_DIR / "rats/third_party/contact_graspnet_pytorch")],
        extra_args=["--no-build-isolation"],
    )
    ms_py = ensure_venv(
        Path("/tmp/ms_venv"),
        "3.11",
        ["PyOpenGL", "glfw", "msgpack", "msgpack-numpy", "-e", f"{RATS_DIR}/rats/third_party/molmospaces[mujoco]"],
    )

    ms_env = {
        **os.environ,
        "MPLBACKEND": "Agg",
        "CUDA_VISIBLE_DEVICES": "1",
        "MUJOCO_GL": "egl",
        "PYOPENGL_PLATFORM": "egl",
        "MUJOCO_EGL_DEVICE_ID": "0",
        "PYTHONPATH": f"{RATS_DIR}:{RATS_DIR}/rats/third_party/molmospaces",
    }
    bootstrap_molmospaces_assets(ms_py, ms_env, min_scenes=max(4, NUM_ITERATIONS + 2))

    services = ServiceManager()
    try:
        services.start(
            "Molmo-7B",
            [hf_py, str(REPO_ROOT / "servers" / "molmo_server.py")],
            port=8122,
            timeout_s=360,
            log_path=Path("/tmp/molmo_server.log"),
            env={**os.environ, "CUDA_VISIBLE_DEVICES": "0", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"},
        )
        services.start(
            "SAM3",
            [sam3_py, "-m", "rats.serving.launch_sam3_server", "--host", "127.0.0.1", "--port", "8114", "--device", "cuda:0"],
            port=8114,
            timeout_s=300,
            log_path=Path("/tmp/sam3_server.log"),
            env={
                **os.environ,
                "CUDA_VISIBLE_DEVICES": "1",
                "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
                "HF_TOKEN": hf_token,
                "PYTHONPATH": f"{RATS_DIR}:{RATS_DIR}/rats/third_party/sam3",
            },
        )
        services.start(
            "Contact-GraspNet",
            [rats_py, "-m", "rats.serving.launch_contact_graspnet_server", "--host", "127.0.0.1", "--port", "8115", "--device", "cuda"],
            port=8115,
            timeout_s=120,
            log_path=Path("/tmp/graspnet_server.log"),
            env={**os.environ, "CUDA_VISIBLE_DEVICES": "1", "PYTHONPATH": str(RATS_DIR), "PYOPENGL_PLATFORM": "egl"},
            cwd=RATS_DIR / "rats/third_party/contact_graspnet_pytorch",
        )
        services.start(
            "PyRoKi IK (CPU)",
            [rats_py, "-m", "rats.serving.launch_pyroki_server"],
            port=8116,
            timeout_s=120,
            log_path=Path("/tmp/pyroki_server.log"),
            env={**os.environ, "JAX_PLATFORMS": "cpu", "CUDA_VISIBLE_DEVICES": "", "PYTHONPATH": str(RATS_DIR)},
            cwd=RATS_DIR,
        )
        Path("/tmp/mlspaces_out").mkdir(parents=True, exist_ok=True)
        services.start(
            "MolmoSpaces",
            [
                ms_py, str(RATS_DIR / "scripts/mlspaces_server.py"),
                "--port", "9270",
                "--task-type", "pick_and_place",
                "--benchmark-dir", str(RATS_DIR / "rats/benchmarks/molmospaces/capx_rats_play_disjoint_from_eval40"),
                "--use-recorded-cameras",
                "--output-dir", "/tmp/mlspaces_out",
                "--lazy-init",
            ],
            port=9270,
            timeout_s=120,
            log_path=Path("/tmp/mlspaces_server.log"),
            env=ms_env,
            cwd=RATS_DIR,
        )
        services.start(
            "NIM-RATs Proxy",
            [hf_py, str(REPO_ROOT / "servers" / "nim_rats_proxy.py")],
            port=8111,
            timeout_s=30,
            log_path=Path("/tmp/nim_rats_proxy.log"),
            env={
                **os.environ,
                "NIM_API_URL": NIM_API_URL,
                "NVIDIA_API_KEY": nvidia_api_key,
                "NIM_MODEL": active_nim_model,
                "NIM_FALLBACK_MODELS": ",".join(NIM_FALLBACK_MODELS),
            },
        )

        verify_services_ready()
        install_stage_b_config()
        write_proxy_route_marker()

        OUT_DIR.mkdir(parents=True, exist_ok=True)
        if RESUME_FROM_DIR:
            resume_src = Path(RESUME_FROM_DIR)
            if not resume_src.is_dir():
                raise FileNotFoundError(f"RATS_RESUME_FROM_DIR does not exist: {resume_src}")
            print(f"[Resume] Restoring prior run state from {resume_src} -> {OUT_DIR}", flush=True)
            shutil.copytree(resume_src, OUT_DIR, dirs_exist_ok=True)

        hosted_tag = f"hosted/{active_nim_model}"
        rats_env = {
            k: v for k, v in os.environ.items()
            if k not in ("OPENAI_API_KEY", "OPENROUTER_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY")
        }
        rats_env.update({
            "MPLBACKEND": "Agg",
            "JAX_PLATFORMS": "cpu",
            "PYTHONUNBUFFERED": "1",
            "PYTHONPATH": str(RATS_DIR),
            "RATS_SUBAGENT_DISABLED": "1",
            "RATS_LLM_MODEL": hosted_tag,
            "RATS_CURATOR_MODEL": hosted_tag,
            "RATS_POLICY_WRITER_MODEL": hosted_tag,
            "RATS_VERIFIER_MODEL": hosted_tag,
            "RATS_DIAGNOSER_MODEL": hosted_tag,
            "RATS_PER_STEP_VERIFIER_MODEL": hosted_tag,
            "RATS_PLANNER_VERIFIER_MODEL": hosted_tag,
            "RATS_FEEDBACK_GENERATOR_MODEL": hosted_tag,
            "RATS_LLM_FALLBACK": "0",
            "RATS_OPENROUTER_URL": "http://127.0.0.1:8111/chat/completions",
            "GRASPNET_SERVICE_URL": "http://127.0.0.1:8115",
            "CUDA_VISIBLE_DEVICES": "1",
            "MUJOCO_GL": "egl",
            "PYOPENGL_PLATFORM": "egl",
            "MUJOCO_EGL_DEVICE_ID": "0",
        })

        rats_cmd = [
            rats_py, str(RATS_DIR / "scripts/run_rats.py"),
            "--config", "env_configs/molmospaces/play_molmospaces_stage_b.yaml",
            "--proposer-temperature", "0.6",
            "--explore", "--play-mode",
            "--iterations", str(NUM_ITERATIONS),
            "--log-agent-io",
            "--snapshot-interval", "1",
            "--output-dir", str(OUT_DIR),
        ]
        if RESUME_FROM_DIR and Path(RESUME_FROM_DIR).exists():
            rats_cmd.extend(["--resume", str(OUT_DIR), "--skip-completed"])

        print(f"\n=== LAUNCHING {NUM_ITERATIONS} LIVE RATs PLAY ITERATIONS ({active_nim_model}) ===", flush=True)
        proc = subprocess.Popen(
            rats_cmd,
            cwd=str(RATS_DIR),
            env=rats_env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            print(line, end="", flush=True)
        proc.wait()
        print("\nRATS EXIT CODE:", proc.returncode, flush=True)

        proxy_log = Path("/tmp/nim_rats_proxy.log")
        if proxy_log.exists():
            print("\n=== PROXY TOKEN & FINISH-REASON LOG (last 30 calls) ===", flush=True)
            lines = [ln for ln in proxy_log.read_text().splitlines() if "[proxy]" in ln]
            print("\n".join(lines[-30:]), flush=True)

        persist_outputs()
    finally:
        services.shutdown_all()


if __name__ == "__main__":
    main()
