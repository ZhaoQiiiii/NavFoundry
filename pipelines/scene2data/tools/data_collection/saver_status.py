"""data_saver 退出状态约定。

0 = 至少完成一次记录
2 = 记录中途被终止
3 = 从未开始记录（未收到目标点信号）
"""


def final_status(completed_recordings, recording_active):
    if recording_active:
        return 2
    if completed_recordings < 1:
        return 3
    return 0
