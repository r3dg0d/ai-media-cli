"""Capabilities the hub routes, with the distinctions the catalog keeps apart."""

from __future__ import annotations

CAPABILITIES: dict[str, dict[str, object]] = {
    "text-to-image": {
        "label": "Text to image",
        "inputs": ["prompt"],
        "outputs": ["image"],
        "subtasks": {"generation": "new image from text"},
    },
    "image-to-image": {
        "label": "Image to image",
        "inputs": ["prompt", "image"],
        "outputs": ["image"],
        "subtasks": {
            "editing": "instruction edit of an existing image (content preserved unless told otherwise)",
            "inpainting": "regenerate only a masked region",
            "image-conditioned": "new image guided by one or more reference images",
        },
    },
    "3d": {
        "label": "3D",
        "inputs": ["image", "prompt"],
        "outputs": ["mesh"],
        "subtasks": {"image-to-3d": "mesh from one or more images", "text-to-3d": "mesh from text"},
    },
    "video-edit": {
        "label": "Video editing / character animation",
        "inputs": ["video", "image", "prompt"],
        "outputs": ["video"],
        "subtasks": {
            "motion-transfer": "drive a reference character with the motion of a video",
            "video-editing": "change an existing video (replace a character, edit content)",
            "video-generation": "new video from text or an image",
        },
    },
    "music": {
        "label": "Prompt to music",
        "inputs": ["prompt", "lyrics"],
        "outputs": ["audio"],
        "subtasks": {"instrumental": "no vocals", "vocal": "sung lyrics"},
    },
    "llm": {
        "label": "Local LLM",
        "inputs": ["messages"],
        "outputs": ["text"],
        "subtasks": {
            "chat": "conversation",
            "structured-output": "JSON constrained by a schema",
            "tool-calling": "function calls",
        },
    },
}


def check_capability(name: str) -> str:
    if name not in CAPABILITIES:
        from ai_media.hub.errors import InvalidRequest

        raise InvalidRequest(
            f"unknown capability {name!r}", hint="one of: " + ", ".join(CAPABILITIES)
        )
    return name
