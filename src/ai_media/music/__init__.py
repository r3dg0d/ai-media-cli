"""prompt2music — local music generation subsystem of ai-media-cli.

Kept import-light: backend worker processes import this package inside
isolated model environments that only carry the model's own dependencies.
"""

from ai_media import __version__

__all__ = ["__version__"]
