"""单步入口：一次只运行用户指定的阶段，不偷偷补跑上下游。

输入：固定配置、Run ID、阶段名；输出：阶段产物清单、状态、耗时和血缘事件。
上一阶段通过文件哈希和输入身份校验后才能使用。status/result 只读，不启动模型。
已发布的运行不可修改；输入、代码或参数变更时，应创建新运行。
"""
from collections import Counter
from pathlib import Path
import uuid

from video2data.common.lineage.naming import dataset_name, DISPLAY_STAGES
from video2data.common.storage.local import atomic_json, check_files, digest, locked, read_json, sha256, local_path
from video2data.common.utils.timing import Recorder, span
from video2data.tasks.registry import VIDEO_ORDER, REGISTRY
from .workflow import Workflow
from .stages import STAGES

# Friendly public aliases, without rewriting legacy events or result keys.
ALIASES = {'annotation':'qwen', 'trajectory':'vipe', 'segmentation':'segments'}


def stage_name(name):
    name = ALIASES.get(name, name)
    if name not in VIDEO_ORDER:
        raise ValueError('unknown_stage')
    return name


def run_path(root, run_id):
    return Path(root)/'runs'/str(uuid.UUID(run_id))


def checked_stage(run, name, previous, config):
    """读取上游清单并核对状态、清单摘要、输入关系和产物哈希。
    只验证，不补跑。缺了上游就明确报错，避免一次单步操作启动整条线。
    """
    path, receipt = run/'stages'/(name+'.json'), run/'stages'/(name+'.state.json')
    if not path.exists() or not receipt.exists():
        raise ValueError('missing_dependency_'+name)
    info = read_json(receipt)
    if info.get('execution') != 'succeeded':
        raise ValueError('unfinished_dependency_'+name)
    if info.get('manifest_sha256') != sha256(path):
        raise ValueError('changed_manifest_'+name)
    if dataset_name(config, info['input_dataset']) != dataset_name(config, previous):
        raise ValueError('changed_dependency_'+name)
    value = read_json(path)
    try:
        check_files(run, value['files'])
    except (ValueError, OSError):
        raise ValueError('changed_artifact_'+name) from None
    return value['value'], info


def prefix(worker, name):
    """按顺序恢复当前阶段之前的 rows 和血缘节点。
    duplicates 是批次配对报告，其他阶段返回样本列表，所以分开保存。
    """
    rows, node, duplicates, history = worker.input_rows(), worker.input_node(), None, []
    for prior in VIDEO_ORDER[:VIDEO_ORDER.index(name)]:
        value, info = checked_stage(worker.run, prior, node, worker.config)
        if prior == 'duplicates':
            duplicates = value
        else:
            rows = value
        history.append(info)
        node = info['output_dataset']
    return rows, node, duplicates, history


def counts(name, value):
    if isinstance(value, list):
        return dict(Counter(r.get(name, {}).get('execution', 'not_executed') for r in value))
    return {value.get('execution', 'not_executed'): 1}


def initialize(config, run_id=None):
    """只生成 Run 身份与冻结配置；返回下一步入口，不调用模型。
    """
    worker = Workflow(config, run_id)
    reused = (worker.run/'identity.json').exists()
    with locked(worker.run/'run.lock'):
        worker.prepare()
        if not (worker.run/'state.json').exists():
            atomic_json(worker.run/'state.json', dict(run_id=worker.id, execution='initialized',
                training_eligible=False, control_mode='manual'))
    return dict(run_id=worker.id, execution=read_json(worker.run/'state.json').get('execution','initialized'),
                next_stage=status(config['root'],worker.id)['next_stage'], reused=reused,
                config=str(worker.run/'config.json'), model_called=False)


def checked_publication(run):
    pub=read_json(run/'publication.json')
    manifest=local_path(pub['manifest_uri'])
    if sha256(manifest)!=pub['manifest_sha256']:
        raise ValueError('changed_publication_manifest')
    check_files(manifest.parent,read_json(manifest)['files'])
    return pub


def result(root, run_id, name, sample_id=None):
    """Read only, including historical runs made with earlier code snapshots."""
    name = stage_name(name)
    run = run_path(root, run_id)
    if name == 'publish':
        return dict(stage=name, **read_json(run/'publication.json'))
    path = run/'stages'/(name+'.json')
    info = read_json(run/'stages'/(name+'.state.json'))
    value = read_json(path)['value'] if path.exists() else None
    if isinstance(value, list):
        value = [dict(sample_id=r['sample_id'], result=r.get(name, {})) for r in value
                 if sample_id is None or r['sample_id'] == sample_id]
        if sample_id and not value:
            raise ValueError('sample_not_in_run')
    return dict(stage=name, title=DISPLAY_STAGES.get(name,name), receipt=info,
                output_manifest=str(path) if path.exists() else None, result=value,
                training_eligible=False)


def status(root, run_id):
    """No Workflow object: status must not create directories/events or start models."""
    run = run_path(root, run_id)
    config = read_json(run/'config.json')
    node = config.get('upstream',{}).get('dataset_version') or 'source_'+digest(config['inputs'])
    published = (run/'publication.json').exists()
    chain_valid, rows = True, []
    for i,name in enumerate(VIDEO_ORDER):
        valid, reason, states = False, None, {}
        info_path = run/'stages'/(name+'.state.json')
        info = read_json(info_path) if info_path.exists() else {}
        if name == 'publish' and published:
            pub = read_json(run/'publication.json')
            try:
                checked_publication(run)
                valid=True
            except (OSError,ValueError):
                valid,reason=False,'changed_publication_files'
            info = dict(execution='succeeded',run_id=pub['publication_run_id'],output_dataset=pub['dataset_version'])
        elif name != 'publish':
            try:
                value, checked = checked_stage(run,name,node,config)
                valid,states=True,counts(name,value)
                info=checked
            except (OSError, ValueError) as exc:
                reason=str(exc) if isinstance(exc,ValueError) else 'missing_dependency_'+name
        reusable=valid and not any(states.get(x) for x in ('failed','blocked'))
        downstream=any((run/'stages'/(later+'.state.json')).exists() for later in VIDEO_ORDER[i+1:])
        ready=chain_valid and not published and (reusable or not downstream)
        if chain_valid and not published and not reusable and downstream:
            reason='downstream_exists_requires_new_run'
        title=DISPLAY_STAGES.get(name,name)
        if name=='qwen': title='内容标注 · '+config['qwen'].get('model','未配置模型')
        if name=='vipe': title='估计轨迹 / 已有轨迹适用性检查 · '+config.get('trajectory',{}).get('backend','vipe')
        description=list(STAGES[name])
        if name=='vipe' and all(s['kind']=='spatialvid' for s in config['inputs']):
            title='轨迹估计适用性检查'
            description[2]='使用来源轨迹，本阶段记录不适用；不调用 ViPE / Pi3'
        rows.append(dict(stage=name, title=title,
            category=REGISTRY.get(name).category,
            input_description=description[1], operation=description[2], output_description=description[3],
            requires=list(VIDEO_ORDER[max(0,i-1):i]), execution=info.get('execution','not_executed'),
            samples=states, artifacts_valid=valid, ready=ready,
            reusable=reusable,
            reason=reason, run_id=info.get('run_id'), input_dataset=info.get('input_dataset'),
            output_dataset=info.get('output_dataset'),
            output_manifest=str(run/'stages'/(name+'.json')) if name!='publish' else str(run/'publication.json')))
        chain_valid=chain_valid and valid
        node=info.get('output_dataset',node)
    return dict(run_id=run_id, published=published, stages=rows,
        next_stage=next((r['stage'] for r in rows if r['ready'] and not r['reusable']), None),
        note='阶段完成不等于样本质量通过；ready 只检查依赖，不代表模型服务已就绪。')


def step(config, run_id, name):
    """用户手动启动某一步的实际入口。
    先锁运行、核对代码/参数和原文件，再读取已完成依赖，最后只执行指定算子。
    下游已经存在时不能直接改写上游；发布后只能读或创建新版本。
    """
    name=stage_name(name)
    run=run_path(config['root'],run_id)
    if not (run/'identity.json').exists():
        raise ValueError('initialize_run_first')
    worker=Workflow(config,run_id)
    with locked(run/'run.lock'):
        # Check frozen identity before touching stage state or invoking any operator.
        if digest(read_json(run/'config.json'))!=worker.config_hash or read_json(run/'identity.json')['code_sha256']!=worker.code_hash:
            raise ValueError('changed_config_or_code_requires_new_run')
        if (run/'publication.json').exists():
            if name=='publish':
                checked_publication(run)
                return dict(result(config['root'],run_id,name), reused=True, model_called=False)
            raise ValueError('published_run_is_immutable_use_new_run')
        rows,node,duplicates,history=prefix(worker,name)
        for source in config['inputs']:
            for entry in [source]+source.get('sidecars',[]):
                if sha256(entry['path'])!=entry['sha256']:
                    raise ValueError('source_changed_requires_new_run')
        worker.history=history
        try:
            value,info=checked_stage(run,name,node,config) if name!='publish' else (None,None)
        except (ValueError,OSError):
            value,info=None,None
        if info and not any(counts(name,value).get(x) for x in ('failed','blocked')):
            return dict(result(config['root'],run_id,name),reused=True,model_called=False)
        if any((run/'stages'/(later+'.state.json')).exists() for later in VIDEO_ORDER[VIDEO_ORDER.index(name)+1:]):
            raise ValueError('downstream_exists_requires_new_run')
        with Recorder(run/'timing/spans.jsonl',run_id).activate(), span('manual.step',kind='run',stage=name):
            if name=='publish':
                acceptance=worker.freeze(rows,duplicates,node)
                return dict(result(config['root'],run_id,name),reused=False,verification=acceptance)
            value,node=worker.run_operation(name,rows,node)
            atomic_json(run/'stage_history.json',worker.history)
            states=counts(name,value)
            execution='partial' if any(states.get(x) for x in ('failed','blocked')) else 'succeeded'
            atomic_json(run/'state.json',dict(run_id=run_id,execution='awaiting_manual_step',
                last_stage=name,stage_execution=execution,samples=states,training_eligible=False))
            # This sends only already persisted events; cannot rerun an operator.
            delivery=worker.box.drain(attempts=1)
        receipt=result(config['root'],run_id,name)
        return dict(receipt,execution=execution,samples=states,reused=False,lineage_delivery=delivery)
