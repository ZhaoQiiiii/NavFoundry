from drone_pipeline.tasks.annotation.vlm_caption import dense_review as policy
from drone_pipeline.tasks.annotation.vlm_caption import dense_review_windows as windows
from drone_pipeline.tasks.annotation.vlm_caption import dense_review_normalize as normalization


def check(result, basis, evidence=()):
    return dict(check='other_visible_problem', result=result, category='object_movement',
                basis=basis, evidence_frames=list(evidence), requirement_ids=[],
                subject='桌脚', reference='地缝', before='与地缝相接', after='离开地缝', reason='检查接触点')


def test_unclear_does_not_pass_or_count_as_a_confirmed_problem():
    category=next(iter(policy.CATEGORIES))
    c=check('insufficient','insufficient_evidence');c['category']=category
    ids=['other_visible_problem']
    result=policy.parse(dict(summary='看不清接触点',decision='retain',checks=[c]),[0,1],ids,[])
    assert (result['decision'],result['basis'],result['problems'])==('reject','evidence_insufficient',[])
    c.update(result='clear',basis='none')
    assert policy.parse(dict(summary='未见异常',decision='retain',checks=[c]),[0,1],ids,[])['decision']=='retain'


def test_byte_bounded_windows_cover_all_native_frames(tmp_path):
    frames=[]
    for i in range(23):
        p=tmp_path/f'{i}.jpg';p.write_bytes(b'x'*20)
        frames.append(dict(path=str(p),source_frame=i,view='full'))
    runs=list(windows.batches(frames,[],byte_limit=180,image_limit=8,overlap=3))
    assert runs[0][0]=='overview'
    assert [runs[0][1][i]['source_frame'] for i in (0,-1)]==[0,22]
    groups=[{f['source_frame'] for f in batch} for _,batch in runs[1:]]
    assert set.union(*groups)==set(range(23))
    assert all(len(a&b)==3 for a,b in zip(groups,groups[1:]))
    assert all(len(batch)*20<=180 for _,batch in runs)


def test_clear_overview_cannot_cancel_problem_in_dense_window():
    normal=check('clear','none')
    problem=check('problem','visible_change',[17,18])
    out=windows.merge([('overview',{'checks':[normal]}),
                       ('native_0015',{'checks':[problem]})],['other_visible_problem'])
    assert out['decision']=='reject'
    assert out['checks'][0]['evidence_frames']==[17,18]


def test_duplicate_and_missing_checks_do_not_hide_evidence():
    normal=check('clear','none')
    problem=check('problem','visible_change',[17,18])
    raw=dict(summary='检查结果',decision='retain',checks=[normal,problem])
    out=normalization.parse(raw,[17,18],['other_visible_problem','end_state'],[])
    assert out['basis']=='model_reported_problem'
    assert out['problems'][0]['evidence_frames']==[17,18]
    assert out['insufficient'][0]['check']=='end_state'
    raw['checks']=[normal,check('problem','visible_change',[999])]
    out=normalization.parse(raw,[17,18],['other_visible_problem'],[])
    assert out['basis']=='evidence_insufficient'
