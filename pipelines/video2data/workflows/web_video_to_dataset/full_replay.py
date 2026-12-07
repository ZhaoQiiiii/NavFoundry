"""全流程重跑的批次入口；复用 batch 和专项工作流，不重写任何算子。

必须先用 batch prepare 在新目录冻结输入。主线按已有十阶段执行，之后
对计划指定的生成视频追加五路检查，形成最终筛选清单。主线 review 包
不代表专项检查或人工审核已完成。失败组保留证据，其他组继续运行。
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from video2data.common.storage.local import atomic_json, locked, read_json, sha256
from .batch import run_group
from video2data.tasks.evaluation.dataset_statistics.batch_report import summarize


def generated_ids(jobs):
    """只检查真正的生成视频；游戏画面和 TartanGround 示例不能混入。"""
    return sorted(r['sample_id'] for j in jobs for r in read_json(j['config'])['inputs']
                  if r.get('kind') in {'generated', 'internal_t2v'})


def write_report(plan_path, state):
    plan = read_json(plan_path); base = Path(plan['root'])
    report = summarize(plan_path)
    root = Path(plan['specialist_root'])
    index = read_json(root/'index.json') if (root/'index.json').exists() else {}
    verification = read_json(root/'verification.json') if (root/'verification.json').exists() else {}
    report.update(execution=state, specialist={k: index.get(k) for k in
        ('expected', 'completed_calls', 'expected_calls', 'finished', 'counts')},
        specialist_verification=verification, human_accuracy_measured=False,
        training_eligible=False)
    atomic_json(base/'full_replay_report.json', report)
    lines = ['# 全部已接入视频：从原片重新处理', '',
             f"输入 {report['input_samples']} 条，已发布 {report['published_samples']} 条。当前状态：{state['status']}。",
             '原片及历史发布不覆盖；未人工确认，训练准入关闭。', '',
             '| 数据组 | 输入数 | 主线验收 | 各阶段耗时（秒） |', '|---|---:|---|---|']
    for g in report['datasets']:
        timings = '；'.join(f'{k} {v:.1f}' for k,v in g['stage_seconds'].items())
        lines.append(f"| {g['name']} | {g['input_samples']} | {'通过' if g.get('validation_passed') else g['status']} | {timings or '未执行'} |")
    lines += ['', '处理内容：重新登记和校验原片 → 全片解码与画质检查 → 重复候选 → 镜头候选与分析范围 → 来源轨迹对齐或 Pi3X 估计 → DeepSeek 完整 Caption 和指令比对 → 语义规则 → 切片 → review 发布及血缘验收。',
              '分析范围只用于模型输入，正式切片在标注之后。SpatialVID 导入原有估计轨迹；其他视频按配置估计相机轨迹，不能据此证明实际飞行速度或无碰撞。', '',
              '生成视频随后独立检查物体出现/消失、固定物体漂移、场景突变、结构变形、实体穿透。仍按整段原片抽帧，避免先切镜掩盖突变。原片不删，输出异常、待看、未检出三个清单。',
              f"专项结果：{index.get('completed_calls', 0)} / {index.get('expected_calls', '尚未准备')} 路已返回；分类：{index.get('counts', {})}。",
              f"专项独立验收：{'通过' if verification.get('passed') else '尚未通过或未执行'}。", '',
              '接口请求耗时包含网络和共享服务排队；本机 GPU 用于 Pi3X，DeepSeek 使用既有远端服务。没有人工标签，不能把工程验收当成识别正确率。', '']
    (base/'full_replay_report.md').write_text('\n'.join(lines))
    return report


def run(plan_path, workers=12):
    plan_path = Path(plan_path).resolve(); plan = read_json(plan_path); base = Path(plan['root'])
    jobs = read_json(base/'jobs.json')['jobs']; state_path = base/'full_replay_state.json'
    with locked(base/'full_replay.lock'):
        identity = dict(plan_sha256=sha256(plan_path), jobs_sha256=sha256(base/'jobs.json'))
        prior = read_json(state_path) if state_path.exists() else {}
        if prior and any(prior.get(k) != v for k,v in identity.items()):
            raise ValueError('replay_plan_changed_new_root_required')
        state = dict(identity, status='running', phase='main', pid=os.getpid(),
                     started=prior.get('started', time.time()), attempt_started=time.time(), outcomes={})
        atomic_json(state_path, state)
        try:
            for job in jobs:
                state.update(dataset=job['name'], phase='main'); atomic_json(state_path, state)
                try:
                    ok = run_group(job)
                    state['outcomes'][job['name']] = dict(passed=ok)
                except Exception as error:
                    # 不把异常吞成成功，也不阻塞没有依赖关系的其他数据组。
                    state['outcomes'][job['name']] = dict(passed=False, error=type(error).__name__)
                atomic_json(state_path, state); write_report(plan_path, state)
            ready = [j for j in jobs if (Path(j['root'])/'runs'/j['run_id']/'publication.json').exists()]
            ids = generated_ids(ready)
            if ids:
                state.update(phase='specialists', dataset=None); atomic_json(state_path, state)
                subset = base/'specialist_sources'; subset.mkdir(exist_ok=True)
                # prepare 读取上游真实发布事件，专项血缘与这次重新跑的主线连接。
                atomic_json(subset/'jobs.json', dict(jobs=ready))
                atomic_json(subset/'plan.json', dict(root=str(subset)))
                from . import badcase_specialists as specialists
                specialists.prepare(plan['specialist_root'], subset/'plan.json', ids=ids)
                specialists.run_all(plan['specialist_root'], workers)
            complete = bool(jobs) and all(o['passed'] for o in state['outcomes'].values())
            expected = generated_ids(jobs)
            verification = Path(plan['specialist_root'])/'verification.json'
            if expected:
                complete = complete and ids == expected and verification.exists() and read_json(verification).get('passed') is True
            state.update(status='complete' if complete else 'needs_attention', phase='finished', ended=time.time())
        except Exception as error:
            state.update(status='needs_attention', error=type(error).__name__, ended=time.time())
            raise
        finally:
            atomic_json(state_path, state); write_report(plan_path, state)
    return state


def main():
    p = argparse.ArgumentParser(); p.add_argument('command', choices=['run', 'status'])
    p.add_argument('--plan', required=True); p.add_argument('--workers', type=int, default=12)
    p.add_argument('--background', action='store_true'); args = p.parse_args()
    if not 1 <= args.workers <= 16: p.error('workers must be 1..16')
    base = Path(read_json(args.plan)['root']); state_path = base/'full_replay_state.json'
    if args.command == 'status':
        state = read_json(state_path) if state_path.exists() else {'status':'not_started'}
        print(json.dumps(state, ensure_ascii=False)); return
    if args.background:
        with locked(base/'full_replay_launch.lock'):
            if state_path.exists():
                old = read_json(state_path)
                if old['status'] == 'running' and Path('/proc', str(old['pid'])).exists():
                    raise ValueError('full_replay_already_running')
            command = [sys.executable, '-m', __spec__.name, 'run', '--plan', str(Path(args.plan).resolve()), '--workers', str(args.workers)]
            with (base/'full_replay.log').open('a') as log:
                process = subprocess.Popen(command, stdout=log, stderr=log, start_new_session=True)
            print(json.dumps({'pid':process.pid, 'log':str(base/'full_replay.log')}))
    else:
        state = run(args.plan, args.workers)
        if state['status'] != 'complete': raise SystemExit(2)


if __name__ == '__main__': main()
