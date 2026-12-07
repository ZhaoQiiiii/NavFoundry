"""Fresh Codex CLI vision calls. No resume, human labels, or peer judgments.

The requested model is checked against the session's actual turn_context. That
is a runtime identity check, not an attestation of the provider's weights.
"""
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time


def session_identity(thread_id, requested, sessions_root=None):
    root = Path(sessions_root or Path.home()/'.codex/sessions')
    paths = list(root.glob(f'*/*/*/*{thread_id}*.jsonl'))
    for path in paths:
        for line in path.open():
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            if event.get('type') == 'turn_context':
                actual = event.get('payload', {}).get('model')
                if actual:
                    return {'requested': requested, 'actual': actual,
                            'verified': actual == requested,
                            'basis': 'codex_session_turn_context',
                            'session_file': str(path)}
    return {'requested': requested, 'actual': None, 'verified': False,
            'basis': 'session_metadata_unavailable'}


def vision_call(folder, model, prompt, images, schema, timeout=600, codex='codex', neutral_context=False):
    """One subprocess is one independent call; callers persist final answers only."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    context_owner = tempfile.TemporaryDirectory(prefix='video-judge-') if neutral_context else None
    context = Path(context_owner.name) if context_owner else folder/'context'
    if not context_owner:
        context.mkdir()
    if context_owner:
        # Neutral paths prevent an otherwise blind call from learning the task
        # category through its working directory or attachment filenames.
        neutral_images=[]
        for i,path in enumerate(images):
            target=context/f'frame_{i:04d}.jpg'
            target.symlink_to(Path(path).resolve());neutral_images.append(target)
        images=neutral_images
    schema_path = context/'output.schema.json'
    schema_path.write_text(json.dumps(schema, ensure_ascii=False))
    final_path = folder/'answer.json'
    argv = [codex, 'exec', '--ignore-user-config', '--skip-git-repo-check',
            '--sandbox', 'read-only', '--model', model,
            '-c', 'model_reasoning_effort="medium"',
            '-c', 'web_search="disabled"', '-C', str(context.resolve()),
            '--json', '--color', 'never', '--output-schema', str(schema_path.resolve()),
            '--output-last-message', str(final_path.resolve())]
    for path in images:
        argv.extend(['--image', str(Path(path).absolute())])
    argv.append('-')
    env = dict(os.environ)
    # Model credentials use Codex's existing login. Unrelated service secrets
    # must not be inherited by the judging process.
    for name in list(env):
        if any(word in name.upper() for word in ('MAAS', 'HF_TOKEN', 'DEEPSEEK', 'QWEN')):
            env.pop(name, None)
    started = time.monotonic()
    process = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                               stderr=subprocess.PIPE, text=True, env=env)
    try:
        stdout, stderr = process.communicate(prompt, timeout=timeout)
    except subprocess.TimeoutExpired:
        process.kill()
        process.communicate()
        raise RuntimeError('codex_call_timeout') from None
    thread_id = None
    usage = None
    tool_used = False
    error_types = []
    for line in stdout.splitlines():
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if event.get('type') == 'thread.started':
            thread_id = event.get('thread_id')
        if event.get('type') == 'turn.completed':
            usage = event.get('usage')
        item = event.get('item', {})
        if item.get('type') in {'command_execution', 'mcp_tool_call', 'web_search', 'file_change'}:
            tool_used = True
        if event.get('type') in {'error', 'turn.failed'}:
            # Preserve error classification, not arbitrary text which might
            # contain environment paths or secrets from unrelated hooks.
            error_types.append(event['type'])
    receipt = {'transport': 'codex_cli', 'thread_id': thread_id,
               'requested_model': model, 'return_code': process.returncode,
               'seconds': time.monotonic()-started, 'usage': usage,
               'tool_used': tool_used, 'error_types': error_types,
               'identity': session_identity(thread_id, model) if thread_id else
                   {'requested': model, 'actual': None, 'verified': False},
               'isolation': 'new_process_new_session_per_call',
               'stderr_present': bool(stderr.strip()),
               'neutral_context': neutral_context}
    (folder/'receipt.json').write_text(json.dumps(receipt, ensure_ascii=False, indent=2))
    if process.returncode != 0 or not final_path.exists():
        raise RuntimeError('codex_call_failed')
    if tool_used:
        raise RuntimeError('judge_used_tools')
    if not receipt['identity']['verified']:
        raise RuntimeError('codex_actual_model_not_verified')
    return json.loads(final_path.read_text()), receipt
