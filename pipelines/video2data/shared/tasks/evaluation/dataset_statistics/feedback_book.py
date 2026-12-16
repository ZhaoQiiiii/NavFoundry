"""把已有反馈页面装订成多页报告：原始人标在前，每轮实验单独一页。

只读取已经保存的展示 JSON，不重跑模型、不修改判断或统计。第一页复用
用户原 HTML，只补页码导航、可访问的媒体路径及跨页定位同一视频的能力。
"""
import argparse
import copy
import json
from pathlib import Path
import re

from video2data.shared.storage.local import atomic_bytes, atomic_json, sha256
from video2data.core.web.backend.resources import asset_path, page_path
from . import feedback_review as review

PAGES = [
    ('comprehensive', '早期综合检查'),
    ('specialists', '早期五路检查'),
    ('v3', 'V3 · 五路完整版'),
    ('deepseek_pilot8', '8条先行试验'),
    ('v6', 'V6 · 证据复查'),
    ('qwen', 'Qwen · 三路检查'),
    ('feedback', 'Qwen · 人标分类筛查'),
    ('regression', '连续帧复查'),
    ('assistant_visual', '本轮助手复看 · 360条'),
    ('qwen35_4b', 'Qwen3.5-4B · 时序拼图筛查'),
]
DATA = re.compile(r'(<script id="feedback-data" type="application/json">)(.*?)(</script>)', re.S)


def json_text(data):
    # 防止原回答中的 </script> 提前结束数据块。
    return json.dumps(data, ensure_ascii=False).replace('<', '\\u003c')


def wrap(html, page_id, catalog, inventory=None):
    """导航是共用外壳，图表和视频弹窗继续使用原反馈页布局。"""
    top = '<link rel="stylesheet" href="feedback_book.css"><main>\n<section id="experiment-book" aria-label="实验分页"></section>'
    html = html.replace('<main>', top, 1)
    html = html.replace('</main>', '<nav id="book-footer" aria-label="实验翻页"></nav></main>', 1)
    meta = json_text(dict(current=page_id, pages=catalog, inventory=inventory))
    return html.replace('</html>', '<script id="feedback-book-data" type="application/json">'+meta+'</script>\n'
                        '<script src="feedback_book.js"></script>\n</html>')


def original_page(source, human, media, catalog, inventory=None):
    """原始 95 条问题、265 条正常及所有原标签保留，排除口径另页展示。"""
    data = copy.deepcopy(human)
    for row in data['videos']:
        row['video_path'] = media[row['sample_id']]
        row['poster'] = ''
    rendered = DATA.sub(lambda m: m[1]+json_text(data)+m[3], source, count=1)
    marker = 'function openVideo(v){'
    if marker not in rendered:
        raise ValueError('original_video_handler_changed')
    rendered = rendered.replace(marker, marker+
        "const u=new URL(location.href);u.searchParams.set('sample',v.sample_id);history.replaceState(null,'',u);"
        "window.dispatchEvent(new Event('feedback-sample-change'));", 1)
    # 在原 IIFE 内使用已有播放入口，不再做第二套播放器。
    tail = " refresh(true);\n})();"
    if tail not in rendered:
        raise ValueError('original_page_init_changed')
    rendered = rendered.replace(tail, " refresh(true);\n const selected=new URLSearchParams(location.search).get('sample');"
        "if(selected){const v=data.videos.find(x=>x.sample_id===selected);if(v)openVideo(v);}\n})();", 1)
    return wrap(rendered, 'original', catalog, inventory)


def build(viewer, human_html):
    viewer = Path(viewer).resolve()
    source = Path(human_html).read_text()
    human = review.read_human(human_html)
    human_ids = {v['sample_id'] for v in human['videos']}
    inventory = json.loads((viewer/'history_inventory.json').read_text()) if (viewer/'history_inventory.json').exists() else None
    # 人标排除项对照是查看方式，不给它编造一轮模型实验。
    if (viewer/'human_focus.json').exists():
        inventory = dict(inventory or {}, focus_page='human_focus.html')
    datasets = {}
    for name, title in PAGES:
        path = viewer/(name+'.json')
        if path.exists():
            data = json.loads(path.read_text())
            ids = [v['sample_id'] for v in data['videos']]
            if len(ids) != len(set(ids)) or not set(ids).issubset(human_ids):
                raise ValueError('page_population_mismatch:'+name)
            if name != 'regression' and data.get('population_scope')!='subset' and set(ids) != human_ids:
                raise ValueError('full_batch_population_mismatch:'+name)
            datasets[name] = data
    if not datasets:
        raise ValueError('no_saved_experiments')
    media = {v['sample_id']:v['video_path'] for d in datasets.values() for v in d['videos']}
    if set(media) != human_ids:
        raise ValueError('original_video_paths_missing')
    if not all((viewer/p).is_file() for p in media.values()):
        raise ValueError('video_not_available')
    catalog = [dict(id='original', title='原始人标', href='index.html', total=len(human_ids), scope='原始统计和标签')]
    for name, title in PAGES:
        if name in datasets:
            data=datasets[name]
            if data.get('model_id')=='deepseek-v4.1-flash-1017-h20':title='DeepSeek1017 · '+title
            catalog.append(dict(id=name, title=title, href=name+'.html', total=data['total'],
                                model_id=data.get('model_id'),history_source=data.get('history_source'),
                                scope='18条回归 + 2条诊断' if name=='regression' else data.get('scope_label','本轮结果')))
    for n, row in enumerate(catalog, 1):
        row['page'] = n

    original = original_page(source, human, media, catalog, inventory)
    atomic_bytes(viewer/'original.html', original.encode())
    atomic_bytes(viewer/'index.html', original.encode())
    template = page_path('feedback_review.html').read_text()
    for name, data in datasets.items():
        data=copy.deepcopy(data)
        titles={p['id']:p['title'] for p in catalog}
        data['title']=titles[name]
        for video in data['videos']:
            for c in video.get('comparison',[]):c['title']=titles.get(c['version'],c['title'])
        rendered = template.replace('__DATA__', json_text(data))
        if name == 'regression':
            rendered = rendered.replace('同一批 360 条', '18 条回归 + 2 条诊断')
        elif data.get('population_scope')=='subset':
            rendered = rendered.replace('同一批 360 条', data.get('scope_label','小批试验'))
        atomic_bytes(viewer/(name+'.html'), wrap(rendered, name, catalog, inventory).encode())
    # 原人标排除两项后的统计仍可查，但不混成一轮模型实验。
    if (viewer/'human.json').exists():
        data = json.loads((viewer/'human.json').read_text())
        atomic_bytes(viewer/'human.html', wrap(template.replace('__DATA__', json_text(data)), 'human', catalog, inventory).encode())
    if (viewer/'human_focus.json').exists():
        from .feedback_scope import render
        data = json.loads((viewer/'human_focus.json').read_text())
        atomic_bytes(viewer/'human_focus.html', wrap(render(template, data), 'human_focus', catalog, inventory).encode())
    for name in ['feedback_book.js', 'feedback_book.css', 'feedback_review.js']:
        atomic_bytes(viewer/name, asset_path(name).read_bytes())
    result = dict(pages=catalog, source_html=str(Path(human_html).resolve()), source_sha256=sha256(human_html),
                  original_statuses=human['statuses'],
                  snapshots={name:sha256(viewer/(name+'.json')) for name in datasets}, judgments_changed=False)
    atomic_json(viewer/'book_manifest.json', result)
    return dict(pages=len(catalog), entry=str(viewer/'index.html'), judgments_changed=False)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--viewer', required=True)
    p.add_argument('--human-html', required=True)
    a = p.parse_args()
    print(json.dumps(build(a.viewer, a.human_html), ensure_ascii=False))
