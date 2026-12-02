"""Export current source only, never historical Git objects, secrets or run data."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import zipfile

TOKEN=re.compile(rb"(?:sk-[A-Za-z0-9_-]{20,}|hf_[A-Za-z0-9]{20,}|gh[pousr]_[A-Za-z0-9]{20,}|-----BEGIN [A-Z ]*PRIVATE KEY-----)")
BANNED_SUFFIXES={".mp4",".bag",".pt",".pth",".safetensors",".ckpt",".pem",".key",".env"}
SKIP={".gitmodules","drone_pipeline/nav_generation/vendor/nav_t2v_pipeline_snapshot_20261005.zip"}
def scan(path):
    rows=[]
    if TOKEN.search(path.read_bytes()):rows.append(path.name)
    if path.suffix==".zip":
        with zipfile.ZipFile(path) as z:
            for member in z.namelist():
                if ".git" in Path(member).parts or Path(member).suffix==".env" or TOKEN.search(z.read(member)):
                    rows.append(path.name+"!"+member)
    return rows

def main():
    p=argparse.ArgumentParser();p.add_argument("--source",required=True);p.add_argument("--output",required=True)
    a=p.parse_args();src=Path(a.source).resolve();dst=Path(a.output).resolve()
    if dst.exists():raise ValueError("export_destination_must_not_exist")
    paths=subprocess.check_output(["git","ls-files","-co","--exclude-standard","-z"],cwd=src).decode().split("\0")
    records=[]
    for name in sorted(set(paths)-{""}):
        path=src/name
        if name in SKIP or not path.is_file():continue
        if path.is_symlink() or path.suffix in BANNED_SUFFIXES or name.endswith((".local.json",".local.yaml")):
            raise ValueError("disallowed_release_file:"+name)
        hits=scan(path)
        if hits:raise ValueError("credential_or_history_scan_failed:"+",".join(hits))
        records.append({"path":name,"sha256":hashlib.sha256(path.read_bytes()).hexdigest(),"bytes":path.stat().st_size})
    dst.mkdir(parents=True)
    for r in records:
        target=dst/r["path"];target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(src/r["path"],target)
    (dst/"RELEASE_SOURCE.json").write_text(json.dumps({"files":records,"history_included":False,"raw_datasets_included":False,
        "scan":"token/private-key/archive-history checks; manual configuration review also required"},indent=2)+"\n")
    print(json.dumps({"files":len(records),"bytes":sum(x["bytes"] for x in records),"destination":str(dst)}))

if __name__=="__main__":main()
