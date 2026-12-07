"""Compatibility names for the existing image cancellation controller."""

from ai_media.shared.cancellation import (
    CancellationControl as CancellationControl,
    JobCancelled as ImageJobCancelled,
    cancellation_offered as cancellation_offered,
    offer_cancellation as offer_cancellation,
    request_cancellation as request_cancellation,
)
