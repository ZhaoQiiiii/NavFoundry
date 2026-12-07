"""Build a deterministic source-only handoff archive; original stays untouched."""
import argparse
import hashlib
import json
from pathlib import Path
import zipfile

def main():
    p=argparse.ArgumentParser();p.add_argument("--source",required=True);p.add_argument("--output",required=True)
    a=p.parse_args();src=Path(a.source);dst=Path(a.output)
    if dst.exists():raise ValueError("refuse_to_overwrite_archive")
    records=[];excluded=[]
    with zipfile.ZipFile(src) as old, zipfile.ZipFile(dst,"w",zipfile.ZIP_DEFLATED) as new:
        for info in sorted(old.infolist(),key=lambda x:x.filename):
            path=Path(info.filename)
            if info.is_dir():continue
            if path.is_absolute() or ".." in path.parts:raise ValueError("unsafe_source_archive")
            if ".git" in path.parts or "__pycache__" in path.parts or path.suffix in {".env",".pyc",".log"}:
                excluded.append(info.filename);continue
            data=old.read(info)
            entry=zipfile.ZipInfo(info.filename,(2020,1,1,0,0,0));entry.compress_type=zipfile.ZIP_DEFLATED
            new.writestr(entry,data)
            records.append({"path":info.filename,"sha256":hashlib.sha256(data).hexdigest()})
    provenance={"original_sha256":hashlib.sha256(src.read_bytes()).hexdigest(),
        "archive_sha256":hashlib.sha256(dst.read_bytes()).hexdigest(),"files":records,
        "excluded_count":len(excluded),"excluded_classes":["nested git history","environment files","bytecode","logs"],
        "source_files_modified":False}
    dst.with_suffix(".provenance.json").write_text(json.dumps(provenance,ensure_ascii=False,indent=2)+"\n")
    print(json.dumps({k:v for k,v in provenance.items() if k!="files"}))

if __name__=="__main__":main()
