"""视频换景的固定准备流程；复用 H3 ref2av 执行器，不复制模型服务。

所有选择在提交前冻结；截图来自原片，不调用图像生成或自动标注模型。
动作是用户选定的生成要求，不冒充从原视频测出的轨迹。
"""
from pathlib import Path
import math
import secrets
import shutil
import time
from drone_pipeline.tasks.processing.standardize.r2v_reference import inspect_upload, crop_reference
from common.storage.local import atomic_json, read_json, sha256

MODEL = 'minimax-h3-pro5000-1-dynamic'
SCENES = {
 'city': ('城市广场', 'a concrete public square with tall glass office buildings, visible pavement joints and street furniture; no fields or suburban roofs'),
 'rock_coast': ('裸岩海岸', 'a bare grey rocky coastline with ocean waves and a broad open sea; no trees, grass, park or buildings'),
 'farmland': ('开阔农田', 'open cultivated fields, visible parallel crop rows and a narrow dirt farm road; no city or ocean'),
 'mountains': ('山地峡谷', 'a mountain valley with large steep rocky slopes clearly filling the background; not a flat field'),
 'shore': ('沙滩岸边', 'a sandy beach, shoreline and open sea; no urban buildings or green fields'),
 'suburb': ('城郊街区', 'a quiet residential outskirts street with low houses, fences and ordinary roads'),
 'sky': ('开阔天空', 'an open sky with natural cloud layers, with at most a thin distant horizon; no product backdrop'),
}
WEATHER = {
 'day': ('自然日光', 'plain natural daylight, neutral colours and normal camera exposure'),
 'overcast': ('阴天', 'overcast daylight, a visibly grey clouded sky and soft natural shadows'),
 'dusk': ('黄昏', 'natural dusk, a dim evening sky, realistic low light without cinematic colour grading'),
 'fog': ('薄雾', 'light natural mist reducing distant contrast while the aircraft remains visible'),
 'rain': ('小雨', 'visible light rainfall and wet surfaces where applicable, realistic overcast illumination'),
 'backlight': ('逆光', 'sunlight from behind the aircraft, realistic silhouette and mild lens glare without exaggerated bloom'),
}
MOTIONS = {
 'approach': ('由远到近飞来', 'start as a small distant aircraft and fly steadily toward the observer, becoming moderately larger; do not stop or hover'),
 'left_right': ('从左向右飞过', 'fly steadily from left to right with a shallow dip then a gentle rise while the observer pans slightly to follow'),
 'right_left': ('从右向左飞过', 'fly steadily from right to left with a shallow dip then a gentle rise while the observer pans slightly to follow'),
 'away': ('从近处飞远', 'fly steadily away from the observer and become smaller toward the horizon'),
}
SUBJECTS = {
 'quadcopter': ('小型四旋翼', 'one small civilian consumer quadcopter with four rigid arms and rotors'),
 'plane': ('小型固定翼飞机', 'one small civilian model airplane with rigid wings and a rigid tail; never bird wings or flapping'),
}

def options():
    return {k: [{'id': i, 'label': v[0]} for i,v in d.items()] for k,d in
            [('scenes',SCENES),('weather',WEATHER),('motions',MOTIONS),('subjects',SUBJECTS)]}


def validate_choices(data):
    for key,table in [('scene',SCENES),('weather',WEATHER),('motion',MOTIONS),('subject',SUBJECTS)]:
        if data.get(key) not in table:raise ValueError('请选择有效的背景、天气、方向和主体。')
    if type(data.get('count')) is not int or not 1<=data['count']<=3:raise ValueError('每次生成1—3条。')
    duration=data.get('duration_seconds',5)
    if type(duration) is not int or duration not in (5,15):raise ValueError('请选择约5秒或15秒。')
    resolution=data.get('resolution','640x480')
    if resolution not in ('640x480','1280x720'):raise ValueError('请选择支持的分辨率。')
    steps=data.get('steps',8)
    if type(steps) is not int or not 1<=steps<=100:raise ValueError('采样步数须为1—100的整数。')
    custom_prompt=data.get('custom_prompt','')
    if not isinstance(custom_prompt,str) or len(custom_prompt)>8000:raise ValueError('自定义Prompt最多8000字。')
    custom_prompt=custom_prompt.strip()
    rewrite_prompt=data.get('rewrite_prompt',True)
    if type(rewrite_prompt) is not bool:raise ValueError('请选择是否让DeepSeek改写。')
    seeds=data.get('seeds')
    if seeds is not None:
        if (not isinstance(seeds,list) or len(seeds)!=data['count'] or
            any(type(x) is not int or not 0<=x<=2**32-1 for x in seeds) or len(set(seeds))!=len(seeds)):
            raise ValueError('种子数量或数值不正确。')
    crops=data.get('crops',[None]*3)
    if not isinstance(crops,list) or len(crops)!=3:raise ValueError('参考框数量错误。')
    for box in crops:
        if box is None:continue
        if (not isinstance(box,list) or len(box)!=4 or any(type(v) not in (float,int) or not math.isfinite(v) for v in box)):
            raise ValueError('参考框格式错误。')
        x,y,w,h=box
        if x<0 or y<0 or w<0.01 or h<0.01 or x+w>1.000001 or y+h>1.000001:raise ValueError('参考框超出画面或太小。')
    return {k:data[k] for k in ['scene','weather','motion','subject','count']}|{'crops':crops,'duration_seconds':duration,'resolution':resolution,'seeds':seeds,
        'steps':steps,'custom_prompt':custom_prompt,'rewrite_prompt':rewrite_prompt}

def prompt_for(c):
    # 自定义全文优先；不能在背后拼回与用户修改相冲突的默认场景。
    if c.get('custom_prompt'):return c['custom_prompt']
    scene=SCENES[c['scene']][1];weather=WEATHER[c['weather']][1];motion=MOTIONS[c['motion']][1]
    seconds=c.get('duration_seconds',5)
    return (f'An ordinary ungraded real-camera recording, one continuous {"five" if seconds==5 else "fifteen"}-second take, from a ground observer. '
      f'Show {SUBJECTS[c["subject"]][1]}. The supplied ORIGINAL frames or crops are references only for the aircraft appearance, '
      f'not the output background or framing. Replace the entire environment with {scene}. Use {weather}. '
      f'The aircraft must {motion}. Keep a small-to-medium subject in the environment, about five to ten percent of image width '
      'for lateral flight; for approach let it grow gradually without filling the frame. Do not enlarge it to match the reference crop. '
      'Preserve rigid structure and aircraft silhouette as closely as possible. Use realistic surfaces, ordinary optical sharpness, '
      'natural imperfections, no painterly strokes, watercolor, CGI smoothing, bloom, advertising render or cinematic colour grade. '
      'No showcase rotation, product turntable, stationary display, giant aircraft, extra aircraft, birds, abrupt cuts, combat, pursuit or text. '
      'Peaceful civilian flight. Do not copy background objects from the references.')

def prepare(root, upload, choices, service, vlm=None):
    root,upload=Path(root),Path(upload);choices=validate_choices(choices)
    if (root/'plan.json').exists():raise ValueError('任务已存在，请恢复原任务或另建新任务。')
    meta=read_json(upload/'upload.json');source=upload/'source.mp4'
    if sha256(source)!=meta['sha256']:raise ValueError('原文件发生变化。')
    root.mkdir(parents=True,exist_ok=True);refs=root/'references';refs.mkdir(exist_ok=True)
    images=[];coordinates=[]
    for i,box in enumerate(choices['crops']):
        p=refs/f'{i}.png';xywh=crop_reference(upload/f'frame_{i}.png',p,box);images.append(str(p.resolve()))
        coordinates.append({**meta['frames'][i],'crop_xywh':xywh,'sha256':sha256(p)})
    atomic_json(refs/'provenance.json',{'source_sha256':meta['sha256'],'frames':coordinates,'image_generation':False})
    instruction='；'.join([SUBJECTS[choices['subject']][0],SCENES[choices['scene']][0],WEATHER[choices['weather']][0],MOTIONS[choices['motion']][0]])
    generated_prompt=prompt_for(choices)
    if vlm:
        from drone_pipeline.tasks.annotation.vlm_caption.background_studio import observe,rewrite
        caption=observe(source,root/'vlm/source_qwen38',vlm['observer'])
        if choices['rewrite_prompt']:
            rewritten=rewrite(caption,generated_prompt,root/'vlm/rewrite_deepseek',vlm['rewriter'])
            # 改写前全文也保留在请求内；关闭改写时则原样交给H3。
            generated_prompt=rewritten['h3_prompt']+'\nFixed requirements: '+generated_prompt
    cases=[]
    width,height=map(int,choices['resolution'].split('x'))
    for i in range(choices['count']):
        cases.append({'id':f'variant_{i+1:02d}','category':'background','category_label':SCENES[choices['scene']][0],
          'source_id':meta['sha256'][:16],'source_label':meta['name'],'reference':str(source.resolve()),
          'source_record':{'path':str(source.resolve()),'source_sha256':meta['sha256'],'reference_sha256':meta['sha256'],
             'duration_s':meta['duration_s'],'note':'用户上传的普通民用视频；动作来自用户选择，不是自动轨迹标注。'},
          'generation_mode':'ref2av','reference_images':images,'reference_frame_times':[f['time_s'] for f in meta['frames']],
          'model':MODEL,'width':width,'height':height,'fps':24,'num_frames':124 if choices['duration_seconds']==5 else 362,'steps':choices['steps'],'seed':choices['seeds'][i] if choices['seeds'] is not None else secrets.randbits(32),
          'prompt':generated_prompt,'prompt_zh':instruction+'。普通相机画面，尽量保持主体外形；原运动不会逐帧传入模型。',
          'preserve':'中远景飞机大小和外形参考；不保证逐帧动作与机身细节一致','change':instruction,'repeat_of':None})
    plan={'root':str(root.resolve()),'title':'视频换景 · '+instruction,'purpose':'civilian_visual_review',
      'namespace':'Civilian_Background_Studio','output_mode':'direct_reference','require_caption':False,'service':service,
      'poll_seconds':10,'max_job_wait_seconds':3600,'cases':cases,'choices':choices,
      'comparison_note':'原片参考帧＋所选背景天气 → MiniMax H3 Pro5000重新生成。不是只换背景的逐帧视频编辑；不能保证机身和运动完全不变。',
      'model_note':'MiniMax H3 / Pro5000参考生成，原视频动作不会逐帧传入。',
      'public_purpose':'普通民用视频的背景天气变化对照，不继承轨迹或训练标签。',
      'limits':f'仅普通民用素材视觉效果。{width}×{height}、24fps、约{choices["duration_seconds"]}秒、{choices["steps"]}步；不使用2K Regenerate或其他生成模型。'}
    if vlm:plan['vlm']=vlm
    from drone_pipeline.tasks.processing.standardize import r2v_reference
    snap=root/'preparation_code';snap.mkdir(exist_ok=True)
    for code in [Path(__file__),Path(r2v_reference.__file__)]:shutil.copy2(code,snap/code.name)
    atomic_json(root/'plan.json',plan);atomic_json(root/'request.json',{'choices':choices,'created_at':time.time()});return plan


def execute(root, public):
    """复用经过验证的提交前持久化/任务ID恢复，成功文件不重新生成。"""
    from drone_pipeline.workflows.generated_video_to_review.r2v_quality import automate
    result=automate(Path(root)/'plan.json',public)
    plan=read_json(Path(root)/'plan.json')
    if plan.get('vlm'):
        from drone_pipeline.tasks.annotation.vlm_caption.background_studio import check_outputs
        check_outputs(root,plan['vlm']['observer'])
    return result
