from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .transformers import DiMTransformer2DModel, DiMTransformer2DModelOutput

__all__ = ["DiMTransformer2DModel", "DiMTransformer2DModelOutput"]


def __getattr__(name: str):
    if name in __all__:
        from .transformers import DiMTransformer2DModel, DiMTransformer2DModelOutput

        return DiMTransformer2DModel if name == "DiMTransformer2DModel" else DiMTransformer2DModelOutput
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
