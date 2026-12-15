"""Allowlisted deployment evidence only; never dump container environments."""
import argparse
import json
import platform
from pathlib import Path
import subprocess
from video2data.common.storage.local import atomic_json,read_json,check_files
from video2data.common.lineage.client import utc_now
from video2data.workflows.mine_rosbag_to_dataset.workflow import environment_report


def command(args):
    return subprocess.check_output(args,text=True).strip()


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--output",required=True)
    args=parser.parse_args()
    images={}
    for name in ("marquezproject/marquez:0.50.0","nginx:1.28-alpine","postgres:14"):
        images[name]={"id":command(["docker","image","inspect",name,"--format","{{.Id}}"]),
                      "repo_digests":json.loads(command(["docker","image","inspect",name,"--format","{{json .RepoDigests}}"] ))}
    mounts={}
    for p in ("/diff/workspace","/home/ubuntu/miles-drone-lineage-repro/state"):
        mounts[p]=command(["findmnt","-n","-o","TARGET,SOURCE,FSTYPE","-T",p])
    services={}
    for service in ("db","api","web"):
        name="miles-drone-lineage-repro-"+service+"-1"
        services[service]={"mounts":json.loads(command(["docker","inspect",name,"--format","{{json .Mounts}}"])),
                           "ports":json.loads(command(["docker","inspect",name,"--format","{{json .HostConfig.PortBindings}}"])),
                           "status":command(["docker","inspect",name,"--format","{{.State.Status}}"])}
    web_root=Path("/home/ubuntu/miles-drone-lineage-repro/state/marquez-web")
    web_provenance=read_json(web_root/"provenance.json")
    check_files(web_root/"dist",web_provenance["files"])
    report={"recorded_at":utc_now(),"host":platform.node(),"runtime":environment_report(),
            "docker_version":command(["docker","version","--format","{{.Server.Version}}"]),
            "docker_root":command(["docker","info","--format","{{.DockerRootDir}}"]),
            "images":images,"web_provenance":web_provenance,"mounts":mounts,"services":services,
            "ffmpeg":command(["ffmpeg","-version"]).splitlines()[0]}
    atomic_json(args.output,report)
    print("Environment evidence saved; no credential fields collected")


if __name__=="__main__":main()
