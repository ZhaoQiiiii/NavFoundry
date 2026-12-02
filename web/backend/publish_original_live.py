"""Add live results to the existing human UI and the attached H3 report."""
import argparse
import json
from pathlib import Path
import re

from common.storage.local import atomic_bytes, atomic_json, digest
from web.backend.resources import asset_path

SCRIPT = 'original_live_review.js'
PAIR_SCRIPT = 'terra_luna_compare.js'
REF = re.compile(r'(?:poster|src)="((?:videos|previews|first_frames)/[A-Za-z0-9_.-]+)"')
CARD = re.compile(r'<select\b[^>]*\bclass="review"[^>]*\bdata-id="([^"]+)"')


def inject(html, src, human_only=False):
    mode=' data-human-only' if human_only else ''
    tag=f'<script src="{src}"{mode}></script>'
    if tag in html:return html
    head,closing,tail=html.rpartition('</html>')
    if not closing:raise ValueError('missing_html_close')
    return head+tag+'\n'+closing+tail


def publish(viewer, attachment):
    viewer,attachment=viewer.resolve(),attachment.resolve()
    live=json.loads((viewer/'live_human_compare.json').read_text())
    known={r['sample_id']:r for r in live['rows']}
    source=(attachment/'report.html').read_text()
    manifest=[json.loads(line) for line in (attachment/'manifest.jsonl').read_text().splitlines()]
    ids={r['sample_id'] for r in manifest}
    if len(ids)!=len(known) or len(manifest)!=len(ids) or ids!=known.keys():
        raise ValueError('report_sample_population_mismatch')
    cards=CARD.findall(source)
    if len(cards)!=len(ids) or set(cards)!=ids:
        raise ValueError('report_cards_do_not_match_manifest')
    assets=set(REF.findall(source))
    prompts={}
    for row in manifest:
        sid=row['sample_id'];current=known[sid]
        name=Path(row['video_path']).name
        target=attachment/'videos'/name
        served=(viewer/current['video_url']).resolve(strict=True)
        if served!=target.resolve(strict=True) or 'videos/'+name not in assets:
            raise ValueError('report_video_does_not_match_current_source')
        instruction=row['instruction'];prompt=row['video_prompt'];prompt_id=row['prompt_id']
        if instruction!=current['human']['prompt'] or digest([instruction,prompt,prompt_id])!=current['prompt_sha256']:
            raise ValueError('report_prompt_does_not_match_current_source:'+sid)
        prompts[sid]=dict(instruction=instruction,prompt=prompt,prompt_id=prompt_id)
    output=viewer/'h3_original'
    for rel in sorted(assets):
        target=attachment/rel
        if not target.is_file() or target.is_symlink():raise ValueError('missing_report_media')
        link=output/rel
        link.parent.mkdir(parents=True,exist_ok=True)
        if not link.is_symlink() and not link.exists():link.symlink_to(target)
        if link.resolve(strict=True)!=target.resolve():raise ValueError('unexpected_report_media_link')
    atomic_json(viewer/'original_review_prompts.json',prompts)
    atomic_bytes(viewer/SCRIPT,asset_path(SCRIPT).read_bytes())
    atomic_bytes(viewer/PAIR_SCRIPT,asset_path(PAIR_SCRIPT).read_bytes())
    for name in ('original.html','index.html'):
        path=viewer/name
        atomic_bytes(path,inject(inject(path.read_text(),SCRIPT),PAIR_SCRIPT).encode())
    atomic_bytes(output/'report.html',inject(source,'../'+SCRIPT).encode())
    augmented=[]
    catalog=json.loads((viewer/'book_manifest.json').read_text())['pages']
    for page in catalog:
        name=page['href']
        if not re.fullmatch(r'[a-z0-9_]+\.html',name) or name in {'index.html','original.html'}:continue
        path=viewer/name
        if not path.is_file():continue
        html=path.read_text()
        if not all(x in html for x in ['id="feedback-data"','id="video-details"','id="video-dialog"']):continue
        rendered=inject(html,SCRIPT,human_only=True)
        if rendered!=html:atomic_bytes(path,rendered.encode())
        augmented.append(name)
    return dict(videos=len(ids),verified_prompts=len(prompts),media=len(assets),model_pages=len(augmented),
                human='original.html',report='h3_original/report.html')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--viewer',required=True,type=Path)
    p.add_argument('--attachment',required=True,type=Path)
    a=p.parse_args()
    print(json.dumps(publish(a.viewer,a.attachment),ensure_ascii=False))
