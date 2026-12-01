"""Harbor plugin that pushes Harbor / Terminal-Bench trials to any OTLP endpoint as OTel GenAI spans."""

from .plugin import OtelGenAIPlugin, build_request

__all__ = ["OtelGenAIPlugin", "build_request"]
__version__ = "0.1.0"
