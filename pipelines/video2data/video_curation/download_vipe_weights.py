"""Stage public upstream ViPE priors, with origin and byte hashes. No user media leaves H20."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import requests
from video2data.common.storage.local import atomic_json, sha256

ROOT = Path("/home/ubuntu/miles-video-curation-v1/gpu/cache")
FILES = [
    ("torch/hub/droid_slam/droid.pth", "https://drive.usercontent.google.com/download?id=1PpqVt1H4maBa_GbPJp4NwxRsd9jk-elh&export=download&confirm=t", "proxy"),
    ("torch/hub/aot/R50_DeAOTL_PRE_YTB_DAV.pth", "https://drive.usercontent.google.com/download?id=1QoChMkTVxdYZ_eBlZhK2acq9KMQZccPJ&export=download&confirm=t", "proxy"),
    ("torch/hub/sam/sam_vit_b_01ec64.pth", "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth", "proxy"),
    ("torch/hub/geocalib/pinhole.tar", "https://github.com/cvg/GeoCalib/releases/download/v1.0/geocalib-pinhole.tar", "proxy"),
    ("torch/hub/checkpoints/groundingdino_swint_ogc.pth", "https://huggingface.co/ShilongLiu/GroundingDINO/resolve/main/groundingdino_swint_ogc.pth", "mirror"),
    ("torch/hub/moge2/moge-2-vitl.pt", "https://huggingface.co/Ruicheng/moge-2-vitl/resolve/main/model.pt", "mirror"),
]


def fetch(item):
    rel, origin, route = item; dest = ROOT/rel; dest.parent.mkdir(parents=True, exist_ok=True)
    receipt = dest.with_name(dest.name+".receipt.json")
    if not receipt.exists():
        url = origin.replace("https://huggingface.co", "https://hf-mirror.com") if route == "mirror" else origin
        session=requests.Session();session.trust_env=False
        if route == "proxy": session.proxies={"http":"http://127.0.0.1:12345","https":"http://127.0.0.1:12345"}
        print("downloading", rel, flush=True)
        with session.get(url, timeout=(20,90), stream=True) as response:
            response.raise_for_status()
            if "text/html" in response.headers.get("Content-Type", ""):
                raise ValueError("received_html_instead_of_weight")
            part=dest.with_name(dest.name+".part")
            with part.open("wb") as out:
                for block in response.iter_content(1024*1024): out.write(block)
            if part.stat().st_size < 1024*1024: raise ValueError("weight_too_small")
            part.rename(dest)
        atomic_json(receipt,{"path":str(dest),"origin":origin,"download_route":route,"sha256":sha256(dest),"size":dest.stat().st_size})
    print("ready",rel,flush=True)


if __name__ == "__main__":
    with ThreadPoolExecutor(max_workers=3) as pool:
        for result in pool.map(fetch, FILES): pass
