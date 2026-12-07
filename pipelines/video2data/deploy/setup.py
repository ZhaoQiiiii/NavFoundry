"""Create private Compose environment. Never print secrets or alter existing ones."""
import argparse
from pathlib import Path
import secrets
import subprocess
from video2data.common.storage.local import atomic_bytes


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--state-dir", required=True)
    args = parser.parse_args()
    root = Path(args.state_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    fs = subprocess.check_output(["findmnt", "-n", "-o", "FSTYPE", "-T", str(root)], text=True).strip()
    if fs.startswith(("nfs", "cifs", "fuse")):
        raise SystemExit("PostgreSQL must use server-local storage")
    env = root / "compose.env"
    if not env.exists():
        atomic_bytes(env, (f"STATE_DIR={root}\nPOSTGRES_PASSWORD={secrets.token_urlsafe(32)}\n").encode())
    print("Private environment ready; filesystem=" + fs)


if __name__ == "__main__":
    main()
