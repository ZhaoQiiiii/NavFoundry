"""Extract the unmodified, digest-verified Marquez 0.50.0 static Web build.

The vendor Node image contains its complete development dependency tree. On
an existing NFS/VFS Docker installation every layer deep-copies that tree.
Serve its identical built frontend with nginx instead; no global Docker change.
"""
import argparse
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import tarfile
import requests
from video2data.common.storage.local import atomic_bytes, atomic_json, inventory

REPO="marquezproject/marquez-web"
VERSION="0.50.0"


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--output",required=True)
    parser.add_argument("--proxy")
    args=parser.parse_args()
    root=Path(args.output)
    if root.exists():raise ValueError("output_already_exists")
    session=requests.Session()
    if args.proxy:session.proxies.update({"http":args.proxy,"https":args.proxy})
    token=session.get("https://auth.docker.io/token",params={"service":"registry.docker.io",
        "scope":"repository:"+REPO+":pull"},timeout=30).json()["token"]
    headers={"Authorization":"Bearer "+token,"Accept":", ".join([
        "application/vnd.oci.image.index.v1+json","application/vnd.oci.image.manifest.v1+json",
        "application/vnd.docker.distribution.manifest.list.v2+json","application/vnd.docker.distribution.manifest.v2+json"])}
    base="https://registry-1.docker.io/v2/"+REPO+"/"
    def fetch(path,expected=None):
        response=session.get(base+path,headers=headers,timeout=90)
        response.raise_for_status()
        data=response.content
        digest="sha256:"+hashlib.sha256(data).hexdigest()
        if expected and digest!=expected:raise ValueError("registry_digest_mismatch")
        return data,digest
    data,tag_digest=fetch("manifests/"+VERSION)
    manifest=json.loads(data)
    image_digest=tag_digest
    if "manifests" in manifest:
        image_digest=next(m["digest"] for m in manifest["manifests"]
            if m.get("platform",{}).get("architecture")=="amd64" and m.get("platform",{}).get("os")=="linux")
        data,_=fetch("manifests/"+image_digest,image_digest)
        manifest=json.loads(data)
    config_digest=manifest["config"]["digest"]
    config=json.loads(fetch("blobs/"+config_digest,config_digest)[0])
    history=[r for r in config["history"] if not r.get("empty_layer",False)]
    if len(history)!=len(manifest["layers"]):raise ValueError("layer_history_mismatch")
    candidates=[(h,l) for h,l in zip(history,manifest["layers"]) if "npm run build" in h.get("created_by","")]
    if len(candidates)!=1:raise ValueError("unique_official_build_layer_required")
    history_row,layer=candidates[0]
    archive_bytes,_=fetch("blobs/"+layer["digest"],layer["digest"])
    entries=[]
    with tarfile.open(fileobj=io.BytesIO(archive_bytes),mode="r:*") as archive:
        for member in archive.getmembers():
            name=PurePosixPath(member.name)
            prefix=PurePosixPath("usr/src/app/dist")
            if not name.is_relative_to(prefix):continue
            relative=name.relative_to(prefix)
            if ".." in relative.parts or any(p.startswith(".wh.") for p in relative.parts):raise ValueError("unsafe_build_entry")
            if member.isdir():continue
            if not member.isfile():raise ValueError("nonregular_build_entry")
            if member.size>100*1024**2:raise ValueError("oversize_build_entry")
            entries.append((relative,archive.extractfile(member).read()))
    if not any(str(p)=="index.html" for p,_ in entries):raise ValueError("static_index_missing")
    root.mkdir(parents=True,exist_ok=False)
    for relative,data in entries:atomic_bytes(root/"dist"/str(relative),data)
    atomic_json(root/"provenance.json",{"vendor_image":REPO+":"+VERSION,"tag_manifest_digest":tag_digest,
        "linux_amd64_manifest_digest":image_digest,"image_config_digest":config_digest,
        "build_layer_digest":layer["digest"],"build_command":history_row["created_by"],
        "frontend_modified":False,"files":inventory(root/"dist"),
        "packaging":"official_static_build_served_by_nginx"})
    print(json.dumps({"output":str(root),"files":len(entries),"image_digest":image_digest,"frontend_modified":False}))


if __name__=="__main__":main()
