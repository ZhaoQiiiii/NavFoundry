"""Prepare the local environment required by the video2data main flow.

Only Python standard-library modules are imported here so the script can run
with the host ``python3`` before repository virtual environments exist.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import tempfile

PROJECT_ROOT = Path(__file__).resolve().parents[4]
PIPELINE_ROOT = PROJECT_ROOT / "pipelines/video2data"
CPU_IMPORTS = (
    "import numpy, scipy, yaml, jsonschema, requests, cv2, scenedetect, "
    "openlineage, huggingface_hub"
)

VIPE_REPOSITORY = "https://github.com/nv-tlabs/vipe.git"
VIPE_COMMIT = "d48641590f1431963d7b5363b7acf7dcbea6ab4d"
VIPE_PYTHON_VERSION = "3.12"
VIPE_TORCH = "torch==2.7.0+cu128"
VIPE_TORCHVISION = "torchvision==0.22.0+cu128"
# gtsam-develop publishes expiring nightly builds; do not pin a dev build that
# disappears from the index after a few days.
VIPE_GTSAM_FALLBACK = "gtsam-develop"
VIPE_TORCH_INDEX = "https://download.pytorch.org/whl/cu128"
VIPE_ROOT = PIPELINE_ROOT / ".venvs/vipe"
VIPE_SOURCE = PIPELINE_ROOT / ".venvs/vipe-src"


class SetupError(RuntimeError):
    """A user-facing environment setup failure."""


def setup_pip_index_url() -> str:
    """Return the optional CPU pip index override."""
    return os.environ.get("VIDEO2DATA_PIP_INDEX_URL", "").strip()


def vipe_torch_index() -> str:
    """Return the torch wheel index, configurable for mirrors."""
    return os.environ.get("VIDEO2DATA_TORCH_INDEX", "").strip() or VIPE_TORCH_INDEX


def vipe_repository() -> str:
    """Return the ViPE git repository, configurable for mirrors."""
    return os.environ.get(
        "VIDEO2DATA_VIPE_REPOSITORY", "").strip() or VIPE_REPOSITORY


def vipe_source_dir(project_root=PROJECT_ROOT) -> Path:
    """Return the configured or default ViPE source checkout directory."""
    configured = os.environ.get("VIDEO2DATA_VIPE_SOURCE", "").strip()
    if configured:
        return Path(configured)
    return Path(project_root) / "pipelines/video2data/.venvs/vipe-src"


def setup_offline() -> bool:
    """Return whether setup should keep Hugging Face caches offline."""
    value = os.environ.get("VIDEO2DATA_SETUP_OFFLINE", "").strip().lower()
    return value in {"1", "true", "yes", "on"}


def run_command(command, *, cwd=None, env=None, capture=False, log_path=None,
                timeout=None):
    """Run one subprocess command, optionally appending output to a log file."""
    if log_path is not None:
        log_path = Path(log_path)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("a", encoding="utf-8") as log:
            log.write("$ " + shlex.join([str(part) for part in command]) + "\n")
            log.flush()
            return subprocess.run(
                command, cwd=cwd, env=env, stdout=log,
                stderr=subprocess.STDOUT, text=True, timeout=timeout,
                check=False)
    return subprocess.run(
        command, cwd=cwd, env=env, capture_output=capture, text=True,
        timeout=timeout, check=False)


def command_stdout(result):
    """Return a decoded stdout string from a completed command result."""
    stdout = getattr(result, "stdout", None) or ""
    if isinstance(stdout, bytes):
        stdout = stdout.decode("utf-8", errors="replace")
    return stdout


def command_error_text(result):
    """Return combined stdout/stderr for a completed command result."""
    stdout = getattr(result, "stdout", None) or ""
    stderr = getattr(result, "stderr", None) or ""
    if isinstance(stdout, bytes):
        stdout = stdout.decode("utf-8", errors="replace")
    if isinstance(stderr, bytes):
        stderr = stderr.decode("utf-8", errors="replace")
    return "\n".join(part.strip() for part in (stdout, stderr) if part.strip())


def require_success(result, action):
    """Raise SetupError when a command result reports a non-zero exit."""
    if getattr(result, "returncode", 1) != 0:
        detail = command_error_text(result)
        message = f"{action}失败（exit {result.returncode}）"
        if detail:
            message += f":\n{detail}"
        raise SetupError(message)


def check_host(runner=run_command):
    """Check host tools required by the managed main flow."""
    missing = []
    ffmpeg_path = shutil.which("ffmpeg")
    ffprobe_path = shutil.which("ffprobe")
    if ffmpeg_path is None:
        missing.append("ffmpeg 未找到；请人工安装 ffmpeg（需要 libx264）")
    else:
        result = runner([ffmpeg_path, "-version"], capture=True)
        if result.returncode != 0:
            missing.append("ffmpeg -version 执行失败")
    if ffprobe_path is None:
        missing.append("ffprobe 未找到；请人工安装 ffmpeg")
    else:
        result = runner([ffprobe_path, "-version"], capture=True)
        if result.returncode != 0:
            missing.append("ffprobe -version 执行失败")
    if ffmpeg_path is not None:
        result = runner(
            [ffmpeg_path, "-hide_banner", "-encoders"], capture=True)
        stdout = command_stdout(result)
        if result.returncode != 0 or "libx264" not in stdout:
            missing.append("ffmpeg 缺少 libx264 编码器")
    nvidia_smi = shutil.which("nvidia-smi")
    if nvidia_smi is None:
        missing.append("nvidia-smi 未找到；需要 NVIDIA GPU 驱动与可用 GPU")
    else:
        result = runner([
            nvidia_smi,
            "--query-gpu=index,name,memory.total,memory.free",
            "--format=csv,noheader,nounits",
        ], capture=True)
        stdout = command_stdout(result)
        if result.returncode != 0 or not stdout.strip():
            missing.append("nvidia-smi 未检测到可用 GPU")
    if missing:
        raise SetupError(
            "主机环境缺少必要依赖，请人工安装系统包后重试：\n - "
            + "\n - ".join(missing))


def ensure_pip(venv_python, runner=run_command):
    """Ensure the target virtual environment has a working pip module."""
    probe = runner([str(venv_python), "-m", "pip", "--version"], capture=True)
    if probe.returncode == 0:
        return
    repair = runner(
        [str(venv_python), "-m", "ensurepip", "--upgrade"], capture=True)
    require_success(repair, "修复 venv pip ")
    verify = runner([str(venv_python), "-m", "pip", "--version"], capture=True)
    if verify.returncode != 0:
        detail = command_error_text(verify)
        raise SetupError(f"venv 缺少可用的 pip: {detail or venv_python}")


def verify_cpu_imports(venv_python, runner=run_command):
    """Verify the CPU virtual environment can import pipeline dependencies."""
    result = runner([str(venv_python), "-c", CPU_IMPORTS], capture=True)
    if result.returncode != 0:
        detail = command_error_text(result)
        raise SetupError(
            f"CPU 依赖导入校验失败: {detail or result.returncode}")


def setup_cpu_environment(project_root=PROJECT_ROOT, runner=run_command):
    """Create or repair the repository CPU virtual environment."""
    project_root = Path(project_root)
    venv_python = project_root / ".venv/bin/python"
    requirements = PIPELINE_ROOT / "requirements.txt"
    stamp = project_root / ".venv/.video2data-requirements.sha256"
    requirements_digest = sha256_file(requirements)
    if (venv_python.exists() and stamp.is_file()
            and stamp.read_text(encoding="utf-8").strip()
            == requirements_digest):
        try:
            verify_cpu_imports(venv_python, runner=runner)
        except SetupError:
            pass
        else:
            return venv_python
    if not venv_python.exists():
        result = runner([
            sys.executable, "-m", "venv", str(project_root / ".venv")])
        require_success(result, "创建 CPU 虚拟环境")
    ensure_pip(venv_python, runner=runner)
    install_command = [str(venv_python), "-m", "pip", "install"]
    index_url = setup_pip_index_url()
    if index_url:
        install_command.extend(["--index-url", index_url])
    install_command.extend(["-r", str(requirements)])
    result = runner(install_command)
    require_success(result, "安装 CPU 依赖")
    verify_cpu_imports(venv_python, runner=runner)
    stamp.parent.mkdir(parents=True, exist_ok=True)
    stamp.write_text(requirements_digest + "\n", encoding="utf-8")
    return venv_python


def ensure_vipe_source(source_dir=VIPE_SOURCE, runner=run_command):
    """Fetch or reuse the ViPE source checkout at the pinned commit."""
    source_dir = Path(source_dir)
    if shutil.which("git") is None:
        raise SetupError("git 未找到；无法获取 ViPE 源码")
    if not (source_dir / ".git").exists():
        source_dir.parent.mkdir(parents=True, exist_ok=True)
        setup_commands = (
            ["git", "init", str(source_dir)],
            ["git", "-C", str(source_dir), "remote", "add", "origin",
             vipe_repository()],
            ["git", "-C", str(source_dir), "fetch", "--depth", "1", "origin",
             VIPE_COMMIT],
            ["git", "-C", str(source_dir), "checkout", "--detach",
             "FETCH_HEAD"],
        )
        for command in setup_commands:
            require_success(
                runner(command, capture=True), "准备 ViPE 源码")
        return source_dir
    status = runner(
        ["git", "-C", str(source_dir), "status", "--porcelain"],
        capture=True)
    require_success(status, "检查 ViPE 源码工作区")
    if command_stdout(status).strip():
        raise SetupError(f"ViPE 源码目录存在未提交修改: {source_dir}")
    head = runner(
        ["git", "-C", str(source_dir), "rev-parse", "--verify", "HEAD"],
        capture=True)
    if (getattr(head, "returncode", 1) != 0
            or command_stdout(head).strip() != VIPE_COMMIT):
        require_success(
            runner([
                "git", "-C", str(source_dir), "fetch", "--depth", "1",
                "origin", VIPE_COMMIT,
            ], capture=True),
            "更新 ViPE 源码")
        require_success(
            runner([
                "git", "-C", str(source_dir), "checkout", "--detach",
                "FETCH_HEAD",
            ], capture=True),
            "切换到固定 ViPE 提交")
    return source_dir


def conda_executable():
    """Resolve conda from PATH, CONDA_EXE, or common install prefixes."""
    if shutil.which("conda") is not None:
        return "conda"
    candidates = []
    configured = os.environ.get("CONDA_EXE")
    if configured:
        candidates.append(Path(configured))
    roots = [Path.home(), Path("/opt"), Path("/usr/local"),
             *PROJECT_ROOT.parents]
    for root in roots:
        for name in ("miniconda3", "anaconda3", "miniforge3", "mambaforge",
                     "conda"):
            candidates.extend((root / name / "bin/conda",
                               root / name / "condabin/conda"))
    for candidate in candidates:
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return str(candidate)
    raise SetupError(
        "conda 未找到；请安装 conda/mamba 以创建 ViPE 构建工具链")


def ensure_vipe_toolchain(source_dir, toolchain_dir, runner=run_command):
    """Create or reuse the conda toolchain required to compile ViPE."""
    source_dir = Path(source_dir)
    toolchain_dir = Path(toolchain_dir)
    uv_path = toolchain_dir / "bin/uv"
    nvcc_path = toolchain_dir / "bin/nvcc"
    if uv_path.exists() and nvcc_path.exists():
        return toolchain_dir
    conda = conda_executable()
    environment_file = source_dir / "envs/cu128.yml"
    if not environment_file.is_file():
        raise SetupError(f"ViPE 工具链定义不存在: {environment_file}")
    result = runner([
        conda, "env", "create", "--prefix", str(toolchain_dir),
        "-f", str(environment_file),
    ])
    require_success(result, "创建 ViPE conda 工具链")
    if not uv_path.exists() or not nvcc_path.exists():
        raise SetupError(
            f"ViPE 工具链不完整，缺少 {uv_path} 或 {nvcc_path}；"
            f"请删除 {toolchain_dir} 后重试")
    return toolchain_dir


def build_vipe_requirements(source_dir):
    """Read ViPE runtime dependencies with local CUDA/build overrides."""
    import tomllib
    pyproject_path = Path(source_dir) / "pyproject.toml"
    try:
        pyproject = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError) as error:
        raise SetupError(f"无法读取 ViPE pyproject.toml: {error}") from error
    dependencies = (pyproject.get("project") or {}).get("dependencies")
    if not isinstance(dependencies, list):
        raise SetupError("ViPE pyproject.toml 缺少 project.dependencies")
    excluded = {"torch", "torchvision", "gtsam-develop"}
    requirements = []
    for requirement in dependencies:
        if not isinstance(requirement, str):
            raise SetupError(f"ViPE 依赖格式无效: {requirement!r}")
        match = re.match(r"^\s*([A-Za-z0-9][A-Za-z0-9._-]*)", requirement)
        name = match.group(1).lower().replace("_", "-") if match else ""
        if name in excluded:
            continue
        requirements.append(requirement)
    requirements.extend([
        VIPE_GTSAM_FALLBACK,
        "setuptools>=77",
        "wheel",
    ])
    return requirements


def detect_torch_cuda_arch(runner=run_command):
    """Return the PyTorch CUDA arch list for the local GPUs."""
    override = os.environ.get("TORCH_CUDA_ARCH_LIST")
    if override:
        return override
    result = runner([
        "nvidia-smi", "--query-gpu=compute_cap",
        "--format=csv,noheader,nounits",
    ], capture=True)
    require_success(result, "检测 GPU CUDA 架构")
    architectures = []
    for line in command_stdout(result).splitlines():
        value = line.strip()
        if not value:
            continue
        if not re.fullmatch(r"\d+\.\d+", value):
            raise SetupError(f"无法解析 GPU compute_cap: {value!r}")
        architectures.append(value)
    if not architectures:
        raise SetupError("nvidia-smi 未返回 GPU compute_cap")
    return " ".join(sorted(set(architectures)))


def vipe_environment_valid(vipe_root, runner=run_command):
    """Return whether the isolated ViPE environment passes its checks."""
    vipe_root = Path(vipe_root)
    vipe_executable = vipe_root / "bin/vipe"
    python = vipe_root / "bin/python"
    if not vipe_executable.is_file() or not python.is_file():
        return False
    try:
        cuda_check = runner([
            str(python), "-c",
            "import torch, vipe; assert torch.cuda.is_available()",
        ], capture=True)
        if getattr(cuda_check, "returncode", 1) != 0:
            return False
        help_check = runner([str(vipe_executable), "--help"], capture=True)
        if getattr(help_check, "returncode", 1) != 0:
            return False
    except (OSError, subprocess.SubprocessError):
        return False
    return True


def install_vipe_environment(source_dir, toolchain_dir, vipe_root,
                             runner=run_command):
    """Create the isolated Python/CUDA environment and build ViPE from source."""
    source_dir = Path(source_dir)
    toolchain_dir = Path(toolchain_dir)
    vipe_root = Path(vipe_root)
    if vipe_environment_valid(vipe_root, runner=runner):
        return vipe_root
    uv = toolchain_dir / "bin/uv"
    if not uv.is_file():
        raise SetupError(
            f"ViPE 工具链缺少 uv: {uv}；请重新创建 {toolchain_dir}")
    vipe_root.mkdir(parents=True, exist_ok=True)
    require_success(
        runner([
            str(uv), "venv", "--clear", "--python", VIPE_PYTHON_VERSION,
            str(vipe_root),
        ]),
        "创建 ViPE 虚拟环境")
    requirements_path = vipe_root / "requirements.build.txt"
    requirements_path.write_text(
        "\n".join(build_vipe_requirements(source_dir)) + "\n",
        encoding="utf-8")
    build_environment = os.environ.copy()
    build_environment["PATH"] = (
        str(toolchain_dir / "bin") + os.pathsep
        + build_environment.get("PATH", ""))
    build_environment["CUDA_HOME"] = str(toolchain_dir)
    include_dirs = [toolchain_dir / "include"]
    include_dirs.extend(sorted((toolchain_dir / "targets").glob("*/include")))
    visible_includes = [str(path) for path in include_dirs if path.is_dir()]
    if visible_includes:
        existing_cpath = build_environment.get("CPATH")
        if existing_cpath:
            visible_includes.append(existing_cpath)
        build_environment["CPATH"] = os.pathsep.join(visible_includes)
    if not build_environment.get("MAX_JOBS"):
        build_environment["MAX_JOBS"] = "4"
    build_environment["TORCH_CUDA_ARCH_LIST"] = detect_torch_cuda_arch(
        runner=runner)
    python = str(vipe_root / "bin/python")
    uv_command = str(uv)
    log_path = vipe_root / "build.log"
    torch_environment = build_environment.copy()
    torch_environment.pop("UV_DEFAULT_INDEX", None)
    install_commands = (
        ([uv_command, "pip", "install", "--python", python,
          "--index-url", vipe_torch_index(), VIPE_TORCH, VIPE_TORCHVISION],
         torch_environment),
        ([uv_command, "pip", "install", "--python", python,
          "-r", str(requirements_path)],
         build_environment),
        ([uv_command, "pip", "install", "--python", python,
          "--no-deps", "--no-build-isolation", str(source_dir)],
         build_environment),
    )
    for step, (command, environment) in enumerate(install_commands, start=1):
        result = runner(command, env=environment, log_path=log_path)
        require_success(
            result, f"安装 ViPE 依赖（步骤 {step}/{len(install_commands)}）")
    if not vipe_environment_valid(vipe_root, runner=runner):
        raise SetupError(
            f"ViPE 环境安装后校验失败；查看构建日志: {log_path}")
    return vipe_root


def sha256_file(path):
    """Return the hex SHA-256 digest of one file."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def weights_manifest_valid(manifest_path):
    """Validate manifest structure and all referenced file hashes."""
    manifest_path = Path(manifest_path)
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    if not isinstance(manifest, dict):
        return False
    rows = manifest.get("files")
    if not isinstance(rows, list) or not rows:
        return False
    for row in rows:
        if not isinstance(row, dict):
            return False
        path = row.get("path")
        expected = row.get("sha256")
        if not isinstance(path, str) or not isinstance(expected, str):
            return False
        if not os.path.isabs(path):
            return False
        target = Path(path)
        if not target.is_file():
            return False
        try:
            if sha256_file(target) != expected:
                return False
        except OSError:
            return False
    return True


def write_weights_manifest(cache_dirs, manifest_path):
    """Hash cache files and atomically write the runtime weights manifest."""
    cache_dirs = tuple(Path(directory) for directory in cache_dirs)
    manifest_path = Path(manifest_path)
    files = {}
    for directory in cache_dirs:
        if not directory.exists():
            continue
        for path in directory.rglob("*"):
            if not path.is_file():
                continue
            absolute = path.resolve()
            files[absolute] = None
    if not files:
        raise SetupError("未找到任何权重缓存文件，无法生成 manifest")
    rows = [
        {"path": str(path), "sha256": sha256_file(path)}
        for path in sorted(files, key=str)
    ]
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = manifest_path.with_name(manifest_path.name + ".tmp")
    try:
        temporary_path.write_text(
            json.dumps({"files": rows}, indent=2, sort_keys=True) + "\n",
            encoding="utf-8")
        os.replace(temporary_path, manifest_path)
    except OSError:
        temporary_path.unlink(missing_ok=True)
        raise
    return manifest_path


def stage_vipe_weights(vipe_root=VIPE_ROOT, runner=run_command):
    """Warm up ViPE model caches and verify the resulting manifest."""
    vipe_root = Path(vipe_root)
    torch_cache = vipe_root / "cache/torch"
    hf_cache = vipe_root / "cache/hf"
    manifest_path = vipe_root / "weights_manifest.json"
    if weights_manifest_valid(manifest_path):
        return manifest_path
    if manifest_path.exists():
        if not manifest_path.is_file():
            raise SetupError(f"权重 manifest 路径不是文件: {manifest_path}")
        manifest_path.unlink()
    vipe_executable = vipe_root / "bin/vipe"
    if not vipe_executable.is_file():
        raise SetupError(f"ViPE 可执行文件不存在: {vipe_executable}")
    torch_cache.mkdir(parents=True, exist_ok=True)
    hf_cache.mkdir(parents=True, exist_ok=True)
    log_path = vipe_root / "weights-download.log"
    with tempfile.TemporaryDirectory(prefix="vipe-weights-") as temporary_dir:
        temporary_path = Path(temporary_dir)
        clip_path = temporary_path / "clip.mp4"
        output_path = temporary_path / "output"
        try:
            video_result = runner([
                "ffmpeg", "-v", "error",
                "-f", "lavfi",
                "-i", "testsrc2=size=320x240:rate=10:duration=2.0",
                "-c:v", "libx264", "-threads", "1",
                "-pix_fmt", "yuv420p", "-y", str(clip_path),
            ], capture=True)
        except OSError as error:
            raise SetupError(
                f"生成权重预热测试视频失败: {error}") from error
        require_success(video_result, "生成权重预热测试视频")
        environment = os.environ.copy()
        environment["TORCH_HOME"] = str(torch_cache)
        environment["HF_HOME"] = str(hf_cache)
        environment["HF_HUB_DISABLE_TELEMETRY"] = "1"
        environment["DO_NOT_TRACK"] = "1"
        environment["PATH"] = (
            str(vipe_executable.parent) + os.pathsep
            + environment.get("PATH", ""))
        if setup_offline():
            environment["HF_HUB_OFFLINE"] = "1"
            environment["TRANSFORMERS_OFFLINE"] = "1"
        else:
            environment.pop("HF_HUB_OFFLINE", None)
            environment.pop("TRANSFORMERS_OFFLINE", None)
        try:
            infer_result = runner([
                str(vipe_executable), "infer", str(clip_path),
                "-p", "default", "-o", str(output_path),
            ], env=environment, log_path=log_path)
        except OSError as error:
            raise SetupError(f"ViPE 权重预热失败: {error}") from error
        require_success(infer_result, "ViPE 权重预热")
    write_weights_manifest((torch_cache, hf_cache), manifest_path)
    if not weights_manifest_valid(manifest_path):
        manifest_path.unlink(missing_ok=True)
        raise SetupError("生成的权重 manifest 校验失败")
    return manifest_path


def provision_vipe(project_root=PROJECT_ROOT, runner=run_command):
    """Provision the complete isolated ViPE environment under .venvs."""
    venvs_root = Path(project_root) / "pipelines/video2data/.venvs"
    source_dir = vipe_source_dir(project_root)
    toolchain_dir = venvs_root / "vipe-toolchain"
    vipe_root = venvs_root / "vipe"
    ensure_vipe_source(source_dir, runner=runner)
    ensure_vipe_toolchain(source_dir, toolchain_dir, runner=runner)
    install_vipe_environment(source_dir, toolchain_dir, vipe_root, runner=runner)
    stage_vipe_weights(vipe_root, runner=runner)
    return vipe_root


def verify_base_config(project_root, runner=run_command):
    """Check base.yaml resolves to local ViPE paths and valid weights."""
    project_root = Path(project_root)
    python = project_root / ".venv/bin/python"
    if not python.is_file():
        raise SetupError(f"CPU 虚拟环境 Python 不存在: {python}")
    base_config = project_root / "pipelines/video2data/configs/base.yaml"
    expected_vipe = project_root / "pipelines/video2data/.venvs/vipe"
    script = (
        "import os; from pathlib import Path; "
        "from video2data.core.runtime.run_config import load_run_config; "
        "from video2data.core.shared.runtime.gpu_runtime import verify_weights; "
        f"config = load_run_config({str(base_config)!r}); "
        "vipe = config['vipe']; "
        "verify_weights(vipe['weights_manifest']); "
        f"expected = Path({str(expected_vipe)!r}).resolve(); "
        "keys = ('executable', 'python', 'weights_manifest'); "
        "assert all(Path(os.path.normpath(vipe[key])).is_relative_to(expected) "
        "for key in keys), vipe"
    )
    environment = os.environ.copy()
    python_path = os.pathsep.join([
        str(project_root / "pipelines"), str(project_root)])
    if environment.get("PYTHONPATH"):
        python_path += os.pathsep + environment["PYTHONPATH"]
    environment["PYTHONPATH"] = python_path
    result = runner(
        [str(python), "-c", script], env=environment, capture=True)
    require_success(result, "配置自检")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        prog="setup.sh",
        description="初始化 video2data 完整运行环境：主机检查、CPU .venv、ViPE 环境、权重与配置自检。",
    )
    return parser.parse_args(argv)


def main(argv=None):
    parse_args(argv)
    try:
        if sys.version_info < (3, 11):
            raise SetupError("需要 Python 3.11 或更高版本")
        check_host()
        setup_cpu_environment()
        provision_vipe()
        verify_base_config(PROJECT_ROOT)
    except SetupError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    print("video2data 完整环境准备完成。")
    print("示例运行命令：")
    print(
        "bash pipelines/video2data/scripts/run.sh "
        "--video-path <abs.mp4>")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
