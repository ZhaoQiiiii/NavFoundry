"""防止把抽帧标注或固定 32 张图片重新当成连续视频输入。"""
from argparse import Namespace
import pytest
from video2data.shared.tasks.acquisition.web_video_ingest.sample_sets import continuous_sequences,validate_source_policy


def names(start,end,trajectory='P000'):
    return [f'{trajectory}/image_lcam_front/{i:06d}_lcam_front.png' for i in range(start,end)]


def test_whole_trajectory_is_not_cut_to_32_frames():
    seq=names(0,423)
    assert continuous_sequences(seq)==[seq]


def test_gap_is_not_silently_bridged_and_short_fragments_are_omitted():
    seq=names(0,200)+names(201,450)+names(500,520)
    result=continuous_sequences(seq)
    assert [len(x) for x in result]==[200,249]
    assert result[1][0].endswith('000201_lcam_front.png')


def test_duplicate_source_frame_breaks_continuity():
    with pytest.raises(ValueError,match='duplicate_native_frame_index'):
        continuous_sequences(names(0,160)+names(159,320))


def test_images_are_paused_before_cache_reuse():
    with pytest.raises(ValueError,match='original_recording'):
        validate_source_policy(Namespace(source='auair',allow_native_sequence=True))
    with pytest.raises(ValueError,match='paused'):
        validate_source_policy(Namespace(source='tartanair',allow_native_sequence=False))
    validate_source_policy(Namespace(source='tartanair',allow_native_sequence=True))
    validate_source_policy(Namespace(source='spatialvid',allow_native_sequence=False))
