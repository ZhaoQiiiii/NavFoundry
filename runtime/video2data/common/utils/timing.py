"""Opt-in monotonic nested timings; no file names, payloads or credentials.

Inclusive spans nest. Exclusive seconds subtract direct child spans, not all
descendants. These are client wall times, never GPU kernel or server queue times.
Only completed spans enter totals; a crash leaves a visible unmatched START.
"""
import contextlib
import contextvars
import functools
import inspect
import json
import time
import uuid
import threading
from pathlib import Path

_recorder = contextvars.ContextVar('pipeline_timing_recorder', default=None)
_stack = contextvars.ContextVar('pipeline_timing_stack', default=())


class Recorder:
    def __init__(self, path, run_id):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.run_id = run_id
        self.attempt_id = str(uuid.uuid4())
        self.lock = threading.Lock()

    def write(self, row):
        with self.lock, self.path.open('a', encoding='utf-8') as stream:
            stream.write(json.dumps(dict(row, run_id=self.run_id, attempt_id=self.attempt_id), ensure_ascii=False)+'\n')
            stream.flush()

    @contextlib.contextmanager
    def activate(self):
        token = _recorder.set(self)
        stack_token = _stack.set(())
        try:
            yield self
        finally:
            _stack.reset(stack_token)
            _recorder.reset(token)


@contextlib.contextmanager
def span(_name, kind='substep', **labels):
    recorder = _recorder.get()
    if recorder is None:
        yield
        return
    stack = _stack.get()
    entry = dict(id=str(uuid.uuid4()), parent_id=stack[-1]['id'] if stack else None,
                 name=_name, kind=kind, labels=labels)
    recorder.write(dict(entry, event='start', unix_time=time.time()))
    started = time.perf_counter()
    token = _stack.set(stack+(entry,))
    status = 'succeeded'
    try:
        yield
    except BaseException:
        status = 'failed'
        raise
    finally:
        elapsed = time.perf_counter()-started
        _stack.reset(token)
        recorder.write(dict(entry, event='end', status=status, seconds=elapsed))


def timed(name, *, kind='substep', argument=None):
    def decorate(fn):
        signature = inspect.signature(fn)
        @functools.wraps(fn)
        def wrapped(*args, **kwargs):
            labels = {}
            if argument:
                value = signature.bind_partial(*args, **kwargs).arguments.get(argument)
                if argument == 'row':
                    labels['sample_id'] = value['sample_id']
                elif argument == 'source':
                    labels['sample_id'] = value.get('sample_id', 'unknown')
                else:
                    labels[argument] = value
            with span(name, kind, **labels):
                return fn(*args, **kwargs)
        return wrapped
    return decorate


def accumulated(name, seconds, count):
    """Write disjoint loop costs once, instead of logging every video frame."""
    recorder = _recorder.get()
    if recorder is None:
        return
    stack = _stack.get()
    entry = dict(id=str(uuid.uuid4()), parent_id=stack[-1]['id'] if stack else None,
                 name=name, kind='accumulated', labels={'count':count})
    recorder.write(dict(entry, event='start'))
    recorder.write(dict(entry, event='end', status='succeeded', seconds=seconds))


def recorded_run(fn):
    @functools.wraps(fn)
    def wrapped(self, *args, **kwargs):
        with Recorder(self.run/'timing/spans.jsonl', self.id).activate():
            with span('pipeline.execute', kind='run'):
                return fn(self, *args, **kwargs)
    return wrapped


def report(path):
    path = Path(path)
    if not path.exists():
        return {'available': False, 'reason': 'historical_run_has_no_substep_instrumentation'}
    starts, ends, malformed = {}, {}, 0
    for line in path.read_text().splitlines():
        try:
            row = json.loads(line)
            (starts if row['event']=='start' else ends)[row['id']] = row
        except (ValueError, KeyError):
            malformed += 1
    records = []
    child_seconds = {}
    for end in ends.values():
        child_seconds[end['parent_id']] = child_seconds.get(end['parent_id'],0)+end['seconds']
    for ident, end in ends.items():
        if ident not in starts:
            continue
        children = child_seconds.get(ident,0)
        records.append(dict(end, self_seconds=max(0, end['seconds']-children)))
    roots = [r for r in records if r['kind']=='run']
    return {'available': True, 'clock':'time.perf_counter', 'records':records,
            'attempt_count':len(roots), 'total_wall_seconds':sum(r['seconds'] for r in roots),
            'incomplete_spans':len(set(starts)-set(ends)), 'malformed_lines':malformed,
            'aggregation':'inclusive parent / exclusive self; never sum parent and child durations',
            'request_scope':'HTTP time includes network, service queue and inference; server internals are not separately observable'}
