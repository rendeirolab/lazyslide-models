"""Weight-free unit tests for Mettle 1.5."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
import transformers

from lazyslide_models.base import DenseTokens, ViTModelProtocol
from lazyslide_models.vision.mettle import Mettle15


class _FakeMettleNet(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = SimpleNamespace(
            patch_embed=SimpleNamespace(
                img_size=(224, 224),
                patch_size=(14, 14),
                grid_size=(16, 16),
            ),
            num_prefix_tokens=5,  # 1 CLS + 4 register tokens
        )

    def forward(self, pixel_values, feature_view="cls"):
        b = pixel_values.shape[0]
        tokens = torch.arange(b * 261 * 1536, dtype=torch.float32).reshape(b, 261, 1536)
        cls_emb = tokens[:, 0] + 1.0  # simulate CLS refinement head
        mean_patch = tokens[:, 5:].mean(dim=1)
        cls_mean = torch.cat([cls_emb, mean_patch], dim=-1)
        pooler = cls_emb if feature_view == "cls" else cls_mean
        return SimpleNamespace(
            last_hidden_state=tokens,
            pooler_output=pooler,
            cls_embedding=cls_emb,
            mean_patch_embedding=mean_patch,
            cls_mean_embedding=cls_mean,
        )


@pytest.fixture
def fake_mettle(monkeypatch):
    calls = []

    def _from_pretrained(source, **kwargs):
        calls.append((source, kwargs))
        return _FakeMettleNet()

    monkeypatch.setattr(transformers.AutoModel, "from_pretrained", _from_pretrained)
    return calls


def test_loads_with_trust_remote_code_and_forwards_args(fake_mettle) -> None:
    default_model = Mettle15()
    assert fake_mettle == [
        (
            "slideflow-labs/mettle-1.5",
            {"trust_remote_code": True, "token": None},
        )
    ]
    assert not default_model.model.training

    fake_mettle.clear()
    model = Mettle15(model_path="/tmp/local-mettle", token="hf_test")
    assert fake_mettle == [
        ("/tmp/local-mettle", {"trust_remote_code": True, "token": "hf_test"})
    ]
    assert not model.model.training
    assert isinstance(model, ViTModelProtocol)
    assert model.img_size == (224, 224)
    assert model.patch_size == (14, 14)
    assert model.grid_size == (16, 16)


@pytest.mark.parametrize("bad_view", ["", "invalid"])
def test_invalid_feature_view_raises(fake_mettle, bad_view: str) -> None:
    with pytest.raises(ValueError, match="feature_view"):
        Mettle15(feature_view=bad_view)

    model = Mettle15(feature_view="cls_mean")
    with pytest.raises(ValueError, match="feature_view"):
        model.encode_image(torch.zeros(1, 3, 224, 224), feature_view=bad_view)


def test_encode_image_and_dense_views(fake_mettle) -> None:
    model = Mettle15()
    x = torch.zeros(2, 3, 224, 224)

    cls_out = model.encode_image(x)
    assert cls_out.shape == (2, 1536)

    cls_mean_out = model.encode_image(x, feature_view="cls_mean")
    assert cls_mean_out.shape == (2, 3072)

    dense = model.encode_image_dense(x)
    assert isinstance(dense, DenseTokens)
    assert dense.cls_token.shape == (2, 1536)
    assert dense.patch_tokens.shape == (2, 256, 1536)
    assert torch.equal(dense.cls_token, cls_out)
    assert torch.allclose(
        cls_mean_out,
        torch.cat([dense.cls_token, dense.patch_tokens.mean(dim=1)], dim=-1),
    )

    model_cls_mean = Mettle15(feature_view="cls_mean")
    assert model_cls_mean.encode_image(x).shape == (2, 3072)
    override_cls = model_cls_mean.encode_image(x, feature_view="cls")
    assert override_cls.shape == (2, 1536)
    assert torch.equal(override_cls, cls_out)
