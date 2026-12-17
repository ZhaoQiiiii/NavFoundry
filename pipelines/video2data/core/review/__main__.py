"""CLI: review one exported dataset and remove rejected sequences from disk."""

import argparse
import json
import threading
import webbrowser
from pathlib import Path

from video2data.core.review.server import create_server


def build_parser():
    parser = argparse.ArgumentParser(
        description="Open the offline review page and apply its decisions to disk.")
    parser.add_argument("--dataset", required=True,
                        help="Path to dataset_<id>/ package.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("--no-open", action="store_true",
                        help="Print the review URL without opening a browser.")
    return parser


def summary(server, dataset_dir, interrupted=False):
    state = server.review_state
    return {
        "ok": not interrupted,
        "dataset": str(dataset_dir),
        "dataset_id": state.index["dataset_id"],
        "processed_sources": sorted(state.processed_sources),
        "removed_sequences": list(state.removed_sequences),
        "remaining_sequences": state.index["counts"]["sequences"],
        "complete": state.complete(),
    }


def main(argv=None):
    args = build_parser().parse_args(argv)
    dataset_dir = Path(args.dataset).expanduser().resolve()
    server = None
    try:
        server = create_server(dataset_dir, args.host, args.port)
        state = server.review_state
        if state.complete():
            print(json.dumps(summary(server, dataset_dir), ensure_ascii=False))
            return 0
        port = server.server_address[1]
        host = args.host
        if host in {"0.0.0.0", "::"}:
            host = "127.0.0.1"
        url = "http://%s:%d/" % (host, port)
        print("Review page: " + url, flush=True)
        if not args.no_open:
            threading.Timer(0.2, lambda: webbrowser.open(url)).start()
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            return 130
        print(json.dumps(summary(server, dataset_dir), ensure_ascii=False))
        return 0
    except (ValueError, OSError, json.JSONDecodeError) as error:
        print(json.dumps({"error": str(error)}, ensure_ascii=False))
        return 2
    finally:
        if server is not None:
            server.server_close()


if __name__ == "__main__":
    raise SystemExit(main())
