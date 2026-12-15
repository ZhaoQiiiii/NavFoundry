import argparse
import json
from pathlib import Path
import sys
import uuid
from video2data.common.lineage.client import clean_error, Outbox
from video2data.common.storage.local import atomic_json, read_json, locked
from video2data.config import Config
from video2data.tasks.acquisition import acquire
from video2data.tasks.evaluation import verify_run, verify_lineage
from video2data.tasks.delivery import deliver, verify_delivery
from video2data.workflows.mine_rosbag_to_dataset.workflow import MineReviewWorkflow


def main():
    parser = argparse.ArgumentParser(description="Mine review pipeline; no training. Delivery is opt-in")
    parser.add_argument("command",choices=["inspect","run","resume","replay-lineage","verify","lineage",
                                           "deliver","verify-delivery"])
    parser.add_argument("--config",required=True)
    parser.add_argument("--run-id")
    parser.add_argument("--delivery-uri",help="Full file:// or tos:// prefix ending in /<run_id>/; default from config delivery_base_uri")
    parser.add_argument("--sample-id",help="Optional expected episode/sample ID, checked before processing")
    parser.add_argument("--parent-run-id")
    parser.add_argument("--batch-id")
    parser.add_argument("--stop-after-chunks",type=int,help="Fault-injection: leave a nonterminal run after N chunks")
    args = parser.parse_args()
    try:
        c = Config.load(args.config)
        if args.sample_id and acquire(c)["sample_id"] != args.sample_id:
            from video2data.tasks.base import DataError
            raise DataError("sample_identity_mismatch")
        if args.command == "inspect":
            result = acquire(c)
        elif args.command in {"run","resume"}:
            if args.command=="resume" and not args.run_id:
                parser.error("resume requires --run-id")
            workflow = MineReviewWorkflow(c,args.run_id if args.command=="resume" else None,
                                          args.parent_run_id,args.batch_id)
            print(json.dumps({"run_id":workflow.run_id,"run_dir":str(workflow.run_dir)}),flush=True)
            result = workflow.run(stop_after_chunks=args.stop_after_chunks)
        else:
            if not args.run_id:
                parser.error("command requires --run-id")
            run_dir = c.root/"runs"/str(uuid.UUID(args.run_id))
            if args.command=="lineage":
                result = verify_lineage(read_json(run_dir/"state.json"),c.endpoint)
            elif args.command=="verify":
                result = verify_run(c,run_dir)
                atomic_json(run_dir/"reports"/"verification.json",result)
            elif args.command in {"deliver","verify-delivery"}:
                uri = args.delivery_uri or c.delivery_uri(str(uuid.UUID(args.run_id)))
                if args.command=="verify-delivery":
                    result = verify_delivery(c,run_dir,uri)
                else:
                    with locked(run_dir/"run.lock"):
                        result = deliver(c,run_dir,uri)
            else:
                with locked(run_dir/"run.lock"):
                    delivery = Outbox(run_dir/"outbox",c.endpoint).drain()
                    result = verify_run(c,run_dir)
                    result["delivery"] = delivery
                    atomic_json(run_dir/"reports"/"verification.json",result)
                    state = read_json(run_dir/"state.json")
                    state.update(lineage_status="verified" if result["passed"] else "pending",poc_success=result["passed"])
                    atomic_json(run_dir/"state.json",state)
        print(json.dumps(result,ensure_ascii=False,indent=2))
        if result.get("passed") is False or result.get("poc_success") is False:
            return 2
        return 0
    except Exception as exc:
        print(json.dumps({"error":clean_error(exc)},ensure_ascii=False),file=sys.stderr)
        return 1


if __name__=="__main__":
    raise SystemExit(main())
