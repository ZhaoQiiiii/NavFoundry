"""发布人标和本轮各组结果对照页；所有读取均在模型调用之外。"""
import argparse
from datetime import datetime
import json
from pathlib import Path
import time
from zoneinfo import ZoneInfo

from drone_pipeline.tasks.evaluation.dataset_statistics.prompt_screening_human import load
from web.backend.prompt_screening_results import ResultsPublisher, write_changed
from web.backend.resources import page_path


def publish(config_path, output, once=False):
    config = json.loads(Path(config_path).read_text())
    output = Path(output); output.mkdir(parents=True, exist_ok=True)
    (output / 'live_human_compare.html').write_text(page_path('prompt_screening_human.html').read_text())
    exporters = {}
    while True:
        result, runs = load(config)
        for run in runs:
            root = run['root']
            if root not in exporters:
                name = 'live_execution_two_pass.html' if run['root_group'] == 'whole' else 'live_execution.html'
                exporters[root] = ResultsPublisher(root, output, name, write_page=False)
            exporter = exporters[root]
            sources = {r['sample_id']: r for r in run['sources']}
            for row in run['index']['rows']:
                if row.get('successful_calls') or row.get('failed_calls'):
                    detail = exporter.detail(sources[row['sample_id']], run['lane'], row)
                    write_changed(output / 'live_human_details' / run['id'] / (row['sample_id'] + '.json'), detail)
        result['updated_at'] = datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(timespec='seconds')
        write_changed(output / 'live_human_compare.json', result)
        print(json.dumps(dict(updated_at=result['updated_at'],
                              completed={v['id']: v['metrics']['all']['completed'] for v in result['versions']},
                              common=len(result['common_native_ids'])), ensure_ascii=False), flush=True)
        if once:
            return result
        time.sleep(20)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--once', action='store_true')
    args = parser.parse_args()
    publish(args.config, args.output, args.once)
