"""Bound request size without dropping source frames from the dense review."""
from pathlib import Path


def batches(frames, crops, *, byte_limit=3_500_000, image_limit=32, overlap=4):
    """An overview for global questions, then overlapping native-frame windows."""
    if not frames or image_limit <= overlap or overlap < 1:
        raise ValueError('invalid_dense_window_input')
    sizes = {f['path']: Path(f['path']).stat().st_size for f in frames + crops}
    points = [frames[n] for n in sorted({round((len(frames)-1)*i/11) for i in range(12)})]
    while sum(sizes[f['path']] for f in points) > byte_limit and len(points)>2:
        points = [points[0], *points[2:-1:2], points[-1]]
    if sum(sizes[f['path']] for f in points) > byte_limit:
        raise ValueError('dense_overview_exceeds_budget')
    yield 'overview', points
    start = 0
    while start < len(frames):
        end, size = start, 0
        while end < len(frames) and end-start < image_limit:
            item = sizes[frames[end]['path']]
            if size + item > byte_limit:
                break
            size += item
            end += 1
        if end == start or (end < len(frames) and end-start <= overlap):
            raise ValueError('dense_window_exceeds_budget')
        images = frames[start:end]
        for f in crops:
            if frames[start]['source_frame'] <= f['source_frame'] <= frames[end-1]['source_frame']:
                if size + sizes[f['path']] <= byte_limit and len(images) < image_limit:
                    images.append(f)
                    size += sizes[f['path']]
        yield f'native_{start:04d}', images
        if end == len(frames):
            break
        start = end-overlap


def merge(reports, question_ids):
    """Keep every problem; local out-of-range questions must be not_applicable."""
    if not reports or reports[0][0] != 'overview':
        raise ValueError('dense_overview_missing')
    checks = []
    order = {'problem': 3, 'insufficient': 2, 'clear': 1, 'not_applicable': 0}
    for key in question_ids:
        candidates = [c for _, r in reports for c in r['checks'] if c['check'] == key]
        checks.append(max(candidates, key=lambda c: order[c['result']]))
    return dict(summary='；'.join(f"{c['check']}：{c['reason']}" for c in checks),
                decision='reject' if any(order[c['result']] >= 2 for c in checks) else 'retain',
                checks=checks)
