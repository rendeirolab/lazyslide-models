from __future__ import annotations

from typing import Literal

import torch

from lazyslide_models._model_registry import register
from lazyslide_models._utils import hf_access
from lazyslide_models.base import DenseTokens, ImageModel, ModelTask

_HF_HUB_ID = "slideflow-labs/mettle-1.5"
_VALID_FEATURE_VIEWS = ("cls", "cls_mean")


def _validate_feature_view(feature_view: str) -> str:
    if feature_view not in _VALID_FEATURE_VIEWS:
        raise ValueError(
            f"feature_view must be 'cls' or 'cls_mean', got {feature_view!r}"
        )
    return feature_view


@register(
    key="mettle-1.5",
    is_gated=True,
    task=ModelTask.vision,
    license="CC-BY-NC-ND-4.0",
    description="Scanner-resilient robustness fine-tune of H-optimus-0 for histopathology",
    commercial=False,
    hf_url="https://huggingface.co/slideflow-labs/mettle-1.5",
    paper_url="https://doi.org/10.48550/arXiv.2611.31536",
    bib_key="Wen2026-mettle",
    param_size="1.14B",
    encode_dim=1536,
    flops="591.61G",
)
class Mettle15(ImageModel):
    """Mettle 1.5 scanner-resilient pathology tile encoder.

    Robustness fine-tune of H-optimus-0 (ViT-g/14 with four register tokens)
    with a content-conditional CLS refinement head. By default ``encode_image``
    returns the 1536-d refined CLS embedding (``feature_view="cls"``); pass
    ``feature_view="cls_mean"`` to concatenate the mean spatial patch token
    (3072-d).
    """

    def __init__(
        self,
        model_path=None,
        token=None,
        feature_view: Literal["cls", "cls_mean"] = "cls",
    ):
        _validate_feature_view(feature_view)
        try:
            from transformers import AutoModel
        except ImportError:
            raise ImportError(
                "transformers is not installed. You can install it using "
                "`pip install transformers`."
            ) from None

        source = model_path or _HF_HUB_ID
        with hf_access(_HF_HUB_ID):
            self.model = AutoModel.from_pretrained(
                source,
                trust_remote_code=True,
                token=token,
            )
        self.model.eval()
        self.feature_view = feature_view

        patch_embed = self.model.backbone.patch_embed
        self.img_size: tuple[int, int] = patch_embed.img_size
        self.patch_size: tuple[int, int] = patch_embed.patch_size
        self.grid_size: tuple[int, int] = patch_embed.grid_size
        self.num_prefix_tokens: int = int(self.model.backbone.num_prefix_tokens)

    def get_transform(self):
        from torchvision.transforms import InterpolationMode
        from torchvision.transforms.v2 import (
            Compose,
            Normalize,
            Resize,
            ToDtype,
            ToImage,
        )

        # Matches preprocessor_config.json: direct bicubic resize to 224x224
        # (no center crop) and H-optimus-0 normalization constants.
        return Compose(
            [
                ToImage(),
                Resize(
                    size=(224, 224),
                    interpolation=InterpolationMode.BICUBIC,
                    max_size=None,
                    antialias=True,
                ),
                ToDtype(dtype=torch.float32, scale=True),
                Normalize(
                    mean=(0.707223, 0.578729, 0.703617),
                    std=(0.211883, 0.230117, 0.177517),
                ),
            ]
        )

    @torch.inference_mode()
    def encode_image_dense(self, image) -> DenseTokens:
        out = self.model(pixel_values=image, feature_view="cls")
        return DenseTokens(
            cls_token=out.cls_embedding,
            patch_tokens=out.last_hidden_state[:, self.num_prefix_tokens :],
        )

    @torch.inference_mode()
    def encode_image(
        self, image, feature_view: Literal["cls", "cls_mean"] | None = None
    ):
        view = (
            self.feature_view
            if feature_view is None
            else _validate_feature_view(feature_view)
        )
        return self.model(pixel_values=image, feature_view=view).pooler_output
