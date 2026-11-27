"""短时连续帧复查协议；不接收样本名称、任务答案或人工标签。

沿用原分类、Schema 与解析器，只改变检查提示。用于固定旧抽帧的提示对照，
以及覆盖全时间轴的连续原帧窗口。没有证据的正常解释不能覆盖可见矛盾。
"""
import sys
from . import feedback_criteria as base
from . import visual_criteria as transport

VERSION = 'feedback-temporal-v3'
LANES = base.LANES
schema = base.schema
PARSER_VERSION = 'feedback-window-scope-v1'


def parse(text,lane,evidence):
    result=base.parse(text,lane,evidence)
    # 模型常把窗口首帧误写为视频首帧。只修正这一字段的可知性：没有原帧0
    # 就不能断言首帧已有；这不否定窗口内部有前后证据的局部形变/出现。
    # 全视频确有帧0的输入仍使用原有矛盾检查，不能用此处绕过。
    if not any(e['frame']==0 for e in evidence):
        for f in result['findings']:
            f['reported_first_frame_present']=f['first_frame_present']
            if f['first_frame_present']!='uncertain':
                f['first_frame_present']='uncertain'
                f['normalization_flags'].append('video_first_frame_outside_window')
            f['gate_flags']=[x for x in f['gate_flags'] if x not in {
                'first_frame_claim_without_frame_zero','appearance_conflicts_with_first_frame_presence'}]
            f['physical_status']='uncertain' if f['gate_flags'] else f['reported_physical_status']
    else:
        for f in result['findings']:
            # 首帧存在性不是形变、相对滑移的必要前提。元数据引用缺失单列；
            # “首帧已有却说凭空出现”的直接矛盾仍保留，不能借此抹去。
            if f['phenomenon']!='spontaneous_appearance' and 'first_frame_claim_without_frame_zero' in f['gate_flags']:
                f['reported_first_frame_present']=f['first_frame_present']
                f['first_frame_present']='uncertain'
                f['normalization_flags'].append('first_frame_claim_not_cited_independent_of_local_change')
                f['gate_flags'].remove('first_frame_claim_without_frame_zero')
                f['physical_status']='uncertain' if f['gate_flags'] else f['reported_physical_status']
    return result


def prompt(lane):
    focus = ('检查物体从无到有、消失、复制，以及原有物体的部件是否保持一致。'
             if lane == 'presence' else
             '检查同一物体的相对运动、局部部件变化、支撑关系、实体融合和场景结构变化。')
    return (
        '你在检查生成视频的画面连续性，不评价原指令或初始图像是否正确。' + focus + '\n'
        '按时间比较，先选可跟踪对象及其两处具体部件或接触点，再找周围固定参照。'
        '在 before/after 写部件、位置、轮廓、连接关系的实际变化，不能只写物体正常/不正常。'
        '同一个实体不突然出现也可能逐渐长出、融化或改变部件；缓慢变化仍要检查。'
        '物体在画面中的旋转不等于自身转动；相机绕行应伴随合理的视差、遮挡与部件显露顺序。'
        '比较物体与地面接触点、附近纹理和背景，不仅看画面中心位置。\n'
        '允许正常解释，但须写出画面支持：入画路径、遮挡边界、原先可辨认的痕迹、'
        '一致的透视变化等。不要凭空假设有人摆放、物体一直存在或只是鱼眼。'
        '稳定光学畸变可以解释边缘弯曲，不能解释局部零件新增、连接关系重组或实体凭空变化。'
        '同样，正常打开的门、正常行驶的车、首帧已有的无人机都不能仅凭存在或运动判生成错误。\n'
        '每条输入都有原帧号和 PTS。仅对已看到的范围下结论。连续原帧窗口要检查整个过渡，'
        '不能只比较首尾；若只有稀疏采样，无法排除中间遮挡时保留 uncertain。'
        '不要因结果要谨慎而忽略已明确看到的异常；anomaly 需要具体前后证据，'
        'uncertain 是有具体疑点但证据不足，no_visible_anomaly 是未见异常，'
        'not_applicable 用于单纯镜头畸变/模糊。无可见异常也至少记录一个主要对象及其参照。\n'
        + '本路允许的 category：' + ', '.join(base.CODES[lane]) + '；其他画面问题用 __custom，并填写具体原因。\n'
        '保留规定 JSON 全部字段。first_frame_present 指整条视频的原帧0；输入没有帧0时必须填 uncertain。'
        'evidence_frames 只引用真正提供的原帧号，至少两张；抖动至少三张连续原帧。'
        'normal_explanation 可以写“未见支持正常解释的画面”，不可把猜想写成已证实。'
        'summary 用中文一段，结论与 findings 一致。只输出 JSON。'
    )


def inspect(evidence, lane, folder, model, settings):
    return transport.inspect(evidence, lane, folder, model, settings, protocol=sys.modules[__name__])
