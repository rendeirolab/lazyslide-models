"""Weight-free unit tests for CONCH-Z wrapper behavior."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from lazyslide_models.base import DenseTokens
from lazyslide_models.multimodal import CONCHZ


class _StubTrunk(nn.Module):
    num_prefix_tokens = 1

    def __init__(self, dim: int = 8):
        super().__init__()
        self.proj = nn.Linear(3, dim)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        # Mimic [B, 1 + N, D] token output using the parameter dtype
        b = x.shape[0]
        pooled = x.mean(dim=(-2, -1))
        tok = self.proj(pooled).unsqueeze(1).expand(b, 5, -1)
        return tok


class _StubConchZ(nn.Module):
    def __init__(self, dim: int = 8):
        super().__init__()
        self.visual = nn.Module()
        self.visual.trunk = _StubTrunk(dim)
        self.proj_contrast = nn.Parameter(torch.eye(dim))
        self.last_normalize: bool | None = None

    def encode_image(self, image: torch.Tensor, normalize: bool = True) -> torch.Tensor:
        self.last_normalize = normalize
        tokens = self.visual.trunk.forward_features(image)
        out = tokens[:, 0] @ self.proj_contrast
        return F.normalize(out, dim=-1) if normalize else out

    def project_image_features(
        self, features: torch.Tensor, normalize: bool = True
    ) -> torch.Tensor:
        self.last_normalize = normalize
        projected = features.to(self.proj_contrast.dtype) @ self.proj_contrast
        return F.normalize(projected, dim=-1) if normalize else projected


def _make_wrapper(dtype: torch.dtype = torch.float32) -> CONCHZ:
    wrapper = CONCHZ.__new__(CONCHZ)
    wrapper.model = _StubConchZ().to(dtype=dtype).eval()
    return wrapper


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_encode_image_casts_to_model_dtype(dtype: torch.dtype) -> None:
    wrapper = _make_wrapper(dtype=dtype)
    image = torch.randn(3, 16, 16, dtype=torch.float32)

    out = wrapper.encode_image(image)

    assert out.shape == (1, 8)
    assert out.dtype == dtype
    assert wrapper.model.last_normalize is False


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_encode_image_dense_casts_to_model_dtype(dtype: torch.dtype) -> None:
    wrapper = _make_wrapper(dtype=dtype)
    image = torch.randn(2, 3, 16, 16, dtype=torch.float32)

    out = wrapper.encode_image_dense(image)

    assert isinstance(out, DenseTokens)
    assert out.cls_token.shape == (2, 8)
    assert out.patch_tokens.shape == (2, 4, 8)
    assert out.cls_token.dtype == dtype
    assert out.patch_tokens.dtype == dtype


def test_project_image_features_defaults_to_unnormalized() -> None:
    wrapper = _make_wrapper()
    features = torch.full((2, 8), 3.0)

    unnorm = wrapper.project_image_features(features)
    assert wrapper.model.last_normalize is False
    assert torch.allclose(unnorm, features)

    normed = wrapper.project_image_features(features, normalize=True)
    assert wrapper.model.last_normalize is True
    assert torch.allclose(normed.norm(dim=-1), torch.ones(2))
