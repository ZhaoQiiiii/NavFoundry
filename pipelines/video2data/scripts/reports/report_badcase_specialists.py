"""独立汇总已落盘的五路实验；--watch 只观察本任务进程，不启动模型。

后台运行后会在结果目录生成 experiment_report.md / experiment_summary.json。
报告区分模型意见、工程验收和人工正确率，失败和未执行保留原状态。
"""
import argparse
import json
import statistics
import time
from pathlib import Path


def read(path):
    return json.loads(Path(path).read_text())


def report(root):
    root = Path(root)
    index = read(root/'index.json')
    execution = read(root/'execution.json')
    cfg = read(root/'input.json')
    names = {'appearance': '物体出现或消失', 'static_drift': '固定物体漂移',
             'scene_change': '场景突然变化', 'deformation': '结构变形', 'penetration': '实体穿透'}
    timings = {}
    for lane in cfg['settings']['lanes']:
        seconds = sorted(r['lanes'][lane]['seconds'] for r in index['rows'] if r['lanes'][lane].get('execution') == 'succeeded')
        timings[lane] = dict(calls=len(seconds), median=statistics.median(seconds) if seconds else None,
                             p95=seconds[min(len(seconds)-1, int(len(seconds)*.95))] if seconds else None)
    resources = [json.loads(line) for line in (root/'client_resources.jsonl').read_text().splitlines()] if (root/'client_resources.jsonl').exists() else []
    verification = read(root/'verification.json') if (root/'verification.json').exists() else None
    summary = dict(batch=root.name, expected=index['expected'], completed_calls=index['completed_calls'],
                   expected_calls=index['expected_calls'], finished=index['finished'], counts=index['counts'], lane_counts=index['lane_counts'],
                   execution=execution, timings=timings, verification=verification, model=cfg['model']['model'],
                   wall_seconds=(execution.get('ended', time.time())-execution['started']),
                   client_resources=dict(samples=len(resources), rss_peak_mib=max((r['rss_bytes']/1024**2 for r in resources), default=None),
                                         average_cpu_cores=statistics.mean(r['cpu_percent']/100 for r in resources) if resources else None,
                                         coverage='monitor start to process end; prepare excluded', remote_gpu_measured=False),
                   human_accuracy_measured=False)
    rows = ['## 360 条后台实验结果' if index['expected']==360 else '## 先行对照结果', '',
            f"批次：{root.name}。{index['expected']} 条视频，已收到 {index['completed_calls']} / {index['expected_calls']} 份有效专项结果。",
            f"执行状态：{execution['status']}；从启动到本次记录 {summary['wall_seconds']/60:.2f} 分钟。12 是本次启动并发，不代表 12 张显卡。", '',
            '模型合并结果：'+ '；'.join(f'{k} {v} 条' for k,v in index['counts'].items())+'。abnormal=异常，review=有疑点，no_visible_anomaly=未检出明显异常，pending=未查完。', '',
            '| 检查方向 | 有效返回 | 异常 | 待看 | 未检出 | 请求中位数 | P95 |', '|---|---:|---:|---:|---:|---:|---:|']
    for lane, value in timings.items():
        c=index['lane_counts'][lane]
        rows.append(f"| {names[lane]} | {value['calls']} | {c.get('clear_anomaly',0)} | {c.get('uncertain',0)} | {c.get('no_visible_anomaly',0)} | {value['median']:.2f} 秒 | {value['p95']:.2f} 秒 |" if value['calls'] else f"| {names[lane]} | 0 | — | — | — | — | — |")
    r=summary['client_resources']
    rows += ['', '各路异常可能重叠，不能把五行相加当异常视频总数。请求耗时包含排队，五路并发；不相加当批次墙钟时间。', '',
             f"独立校验：{verification}" if verification else '独立校验尚未通过或未运行；不能称全批交付完成。']
    if resources:
        rows += [f"本地调用进程：已采 {len(resources)} 点，RSS 峰值 {r['rss_peak_mib']:.1f} MiB，平均占用约 {r['average_cpu_cores']:.2f} 个 CPU 核。只统计监控启动后的本进程，准备阶段未覆盖。远端 DeepSeek GPU / 显存未实测。"]
    rows += ['', '保留原视频、Caption、已有轨迹、旧判断；本轮只追加专项结果和新 review 清单。没有正式人工标签，没有计算正确率。', '', '### 可直接打开的异常案例']
    for row in [r for r in index['rows'] if r['status']=='abnormal'][:20]:
        lanes='、'.join(names[k] for k in row['abnormal_lanes'])
        rows.append(f"- [{row['task']} · {row['sample_id'][-6:]}](http://192.168.71.182:8140/specialists?batch=batch&sample={row['sample_id']})：{lanes}。")
    rows += ['', '全部案例见页面和冻结清单。上述链接需同公司 Wi-Fi 且本机转发在线。', '']
    (root/'experiment_summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    (root/'experiment_report.md').write_text('\n'.join(rows))
    print(json.dumps({k:summary[k] for k in ('batch','completed_calls','finished','counts','wall_seconds')},ensure_ascii=False))


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--watch',action='store_true');a=p.parse_args();root=Path(a.root)
    if a.watch:
        import psutil
        state=read(root/'execution.json');proc=psutil.Process(state['pid']);proc.cpu_percent(None)
        deadline=time.monotonic()+12*3600
        with (root/'client_resources.jsonl').open('a') as f:
            while time.monotonic()<deadline and read(root/'execution.json')['status']=='running':
                try:
                    row=dict(time=time.time(),cpu_percent=proc.cpu_percent(None),rss_bytes=proc.memory_info().rss,threads=proc.num_threads())
                    f.write(json.dumps(row)+'\n');f.flush()
                except psutil.NoSuchProcess:break
                time.sleep(2)
    report(root)


if __name__=='__main__':main()
