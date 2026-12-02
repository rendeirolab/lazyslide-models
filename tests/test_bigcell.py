"""Unit tests for BigCell registration, validation, loading, and delegation."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from lazyslide_models import MODEL_REGISTRY
from lazyslide_models.base import ModelTask
from lazyslide_models.image_generation.bigcell import BigCell


class _DummyPipeline:
    """Stands in for BigCellPipeline without downloading weights."""

    def __init__(self):
        self.device = None
        self.calls: list[dict] = []
        self.uncond_batch_sizes: list[int] = []

    def to(self, device):
        self.device = torch.device(device)
        return self

    def get_unconditional_embedding(self, batch_size: int = 1):
        self.uncond_batch_sizes.append(batch_size)
        return torch.zeros(batch_size, 1, 1536)

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        if kwargs.get("return_dict", True) is False:
            return (["dummy_image"],)
        return {"images": ["dummy_image"]}


def _bigcell() -> BigCell:
    model = BigCell.__new__(BigCell)
    model.variant = "bigcell-256"
    model.model = _DummyPipeline()
    return model


def _mock_loading(monkeypatch, snapshot_dir: Path):
    """Patch diffusers and snapshot_download to record BigCell.__init__ calls."""
    recorded: dict[str, list] = {"vae": [], "snapshot": [], "pipeline": []}
    fake_vae = object()
    fake_pipe = _DummyPipeline()

    class _FakeVAE:
        @classmethod
        def from_pretrained(cls, source, **kwargs):
            recorded["vae"].append((source, kwargs))
            return fake_vae

    class _FakePipeline:
        @classmethod
        def from_pretrained(cls, path, **kwargs):
            recorded["pipeline"].append((path, kwargs))
            return fake_pipe

    fake_diffusers = SimpleNamespace(
        AutoencoderKLFlux2=_FakeVAE,
        DiffusionPipeline=_FakePipeline,
    )

    def _fake_snapshot_download(repo_id, **kwargs):
        recorded["snapshot"].append((repo_id, kwargs))
        return str(snapshot_dir)

    monkeypatch.setattr(
        "lazyslide_models.image_generation.bigcell.find_spec", lambda name: object()
    )
    monkeypatch.setattr(
        "lazyslide_models.image_generation.bigcell.import_module",
        lambda name: fake_diffusers,
    )
    monkeypatch.setattr("huggingface_hub.snapshot_download", _fake_snapshot_download)
    return recorded, fake_vae, fake_pipe


def test_registration_metadata() -> None:
    assert MODEL_REGISTRY["bigcell"] is BigCell
    assert BigCell.task == ModelTask.image_generation
    assert BigCell.is_gated is False
    assert BigCell.commercial is False
    assert BigCell.license == "CC-BY-NC-ND-4.0"
    assert BigCell.bib_key == "Yellapragada2026-bc"
    assert BigCell.hf_url == "https://huggingface.co/StonyBrook-CVLab/BigCell"
    assert BigCell.github_url == "https://github.com/cvlab-stonybrook/BigCell"
    assert BigCell.paper_url == "https://arxiv.org/abs/2610.14261"


def test_invalid_variant_raises() -> None:
    with pytest.raises(ValueError, match="Unknown BigCell variant"):
        BigCell(variant="bigcell-9999")  # type: ignore[arg-type]


def test_missing_diffusers_raises(monkeypatch) -> None:
    monkeypatch.setattr(
        "lazyslide_models.image_generation.bigcell.find_spec", lambda name: None
    )
    with pytest.raises(ModuleNotFoundError, match="diffusers"):
        BigCell()


def test_old_diffusers_without_flux2_vae_raises(monkeypatch) -> None:
    monkeypatch.setattr(
        "lazyslide_models.image_generation.bigcell.find_spec", lambda name: object()
    )
    monkeypatch.setattr(
        "lazyslide_models.image_generation.bigcell.import_module",
        lambda name: SimpleNamespace(),
    )
    with pytest.raises(ImportError, match="diffusers>=0.36"):
        BigCell()


def test_init_defaults_and_variant_pattern(monkeypatch, tmp_path: Path) -> None:
    recorded, fake_vae, fake_pipe = _mock_loading(monkeypatch, tmp_path / "snap")

    model = BigCell(variant="bigcell-2048", torch_dtype=torch.bfloat16)

    assert model.variant == "bigcell-2048"
    assert model.model is fake_pipe

    assert recorded["vae"] == [
        (
            BigCell.DEFAULT_VAE_REPO,
            {"torch_dtype": torch.bfloat16, "subfolder": "vae"},
        )
    ]
    assert recorded["snapshot"] == [
        (BigCell.REPO_ID, {"allow_patterns": "bigcell-2048/*", "token": None})
    ]
    expected_path = str(tmp_path / "snap" / "bigcell-2048")
    assert recorded["pipeline"] == [
        (
            expected_path,
            {
                "vae": fake_vae,
                "custom_pipeline": expected_path,
                "trust_remote_code": True,
                "torch_dtype": torch.bfloat16,
            },
        )
    ]


def test_init_local_vae_repo_root_uses_subfolder(monkeypatch, tmp_path: Path) -> None:
    recorded, _, _ = _mock_loading(monkeypatch, tmp_path / "snap")
    flux_root = tmp_path / "flux2"
    (flux_root / "vae").mkdir(parents=True)

    BigCell(vae_path=flux_root)

    vae_source, vae_kwargs = recorded["vae"][0]
    assert vae_source == str(flux_root)
    assert vae_kwargs["subfolder"] == "vae"


def test_init_local_vae_direct_dir_omits_subfolder(monkeypatch, tmp_path: Path) -> None:
    recorded, _, _ = _mock_loading(monkeypatch, tmp_path / "snap")
    vae_dir = tmp_path / "flux2_vae"
    vae_dir.mkdir()

    BigCell(vae_path=vae_dir)

    vae_source, vae_kwargs = recorded["vae"][0]
    assert vae_source == str(vae_dir)
    assert "subfolder" not in vae_kwargs


def test_init_forwards_token(monkeypatch, tmp_path: Path) -> None:
    recorded, _, _ = _mock_loading(monkeypatch, tmp_path / "snap")

    BigCell(vae_path="black-forest-labs/FLUX.2-dev", token="hf_secret")

    assert recorded["vae"][0][1]["token"] == "hf_secret"
    assert recorded["snapshot"][0][1]["token"] == "hf_secret"


def test_init_local_model_path_bypasses_snapshot_download(
    monkeypatch, tmp_path: Path
) -> None:
    recorded, _, _ = _mock_loading(monkeypatch, tmp_path / "snap")
    local_dir = tmp_path / "custom_bigcell"
    local_dir.mkdir()

    model = BigCell(model_path=local_dir)

    assert model.variant is None
    assert recorded["snapshot"] == []
    assert recorded["pipeline"][0][0] == str(local_dir)
    assert recorded["pipeline"][0][1]["custom_pipeline"] == str(local_dir)


def test_generate_unconditional_defaults_and_overrides() -> None:
    model = _bigcell()
    images = model.generate(batch_size=2, num_inference_steps=4)
    assert images == ["dummy_image"]
    assert model.model.uncond_batch_sizes == [2]
    call = model.model.calls[-1]
    assert call["uni_embeds"].shape == (2, 1, 1536)
    assert call["num_inference_steps"] == 4
    assert call["guidance_scale"] == 1.0


def test_generate_return_dict_false() -> None:
    model = _bigcell()
    assert model.generate(return_dict=False) == ["dummy_image"]
    grid = torch.randn(1, 1, 1, 1536)
    assert model.generate_conditionally(grid, return_dict=False) == ["dummy_image"]


def test_generate_conditionally_defaults_and_overrides() -> None:
    model = _bigcell()
    grid = torch.randn(1, 2, 2, 1536)
    images = model.generate_conditionally(grid, num_inference_steps=5, top_r=0.25)
    assert images == ["dummy_image"]
    call = model.model.calls[-1]
    assert call["uni_embeds"] is grid
    assert call["num_inference_steps"] == 5
    assert call["guidance_scale"] == 2.0
    assert call["top_r"] == 0.25


@pytest.mark.parametrize("target", ["cpu", "cuda", "cuda:1"])
def test_to_moves_pipeline(target: str) -> None:
    model = _bigcell()
    assert model.to(target) is model
    assert model.model.device == torch.device(target)
