"""Shared review-range policy for materialization and managed export."""


def review_range_rejection(start_frame, end_frame_exclusive):
    """Return why a review/training range must be skipped, or None if usable."""
    if end_frame_exclusive - start_frame < 2:
        return "too_short"
    return None
