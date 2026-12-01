"""THREADS slide encoder unit tests using synthetic local checkpoints."""

from __future__ import annotations

import json

import numpy as np
import torch
from contracts import check_slide_encoder
from inputs import _slide_input_dim

from lazyslide_models import MODEL_REGISTRY
from lazyslide_models.vision.threads import _DEFAULT_CONFIG, THREADS, _ThreadsModel


def _write_synthetic_checkpoint(
    directory, cfg: dict | None = None, *, write_config: bool = True
):
    cfg = cfg or {
        "wsi_encoder": "abmil_mh",
        "hidden_dim": 16,
        "embedding_dim": 12,
        "precision": "bf16",
        "num_wsi_embedder_hidden_layers": 1,
        "n_heads": 2,
        "activation": "softmax",
    }
    if write_config:
        (directory / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    raw_model = _ThreadsModel(cfg)
    # Mirror upstream checkpoint conventions: DDP `module.` prefix + unused molecular keys.
    state_dict = {f"module.{k}": v for k, v in raw_model.state_dict().items()}
    state_dict["module.molecular_encoders.rna.weight"] = torch.zeros(4, 4)
    ckpt_path = directory / "threads_model.pt"
    torch.save(state_dict, ckpt_path)
    return cfg, ckpt_path


def test_threads_registry_and_input_dim() -> None:
    assert MODEL_REGISTRY["threads"] is THREADS
    assert _slide_input_dim(THREADS) == 768


def test_threads_local_load_and_encode(tmp_path) -> None:
    cfg, ckpt_path = _write_synthetic_checkpoint(tmp_path)
    model = THREADS(model_path=tmp_path)
    assert not model.model.training
    assert model.precision == torch.bfloat16

    x2d = torch.randn(8, cfg["embedding_dim"])
    x3d = x2d.unsqueeze(0)
    coords = torch.zeros(1, 8, 2, dtype=torch.long)

    out2d = model.encode_slide(x2d)
    out3d = model.encode_slide(x3d, coords=coords, base_tile_size=256)
    check_slide_encoder(out2d)
    check_slide_encoder(out3d)
    assert out2d["embeddings"].shape == (1, cfg["hidden_dim"])
    assert out2d["embeddings"].dtype == torch.float32
    assert torch.equal(out2d["embeddings"], out3d["embeddings"])
    # Output must convert cleanly to NumPy without bfloat16 TypeError.
    arr = out3d["embeddings"].cpu().numpy()
    assert arr.shape == (1, cfg["hidden_dim"])

    # NumPy input is accepted via torch.as_tensor.
    out_np = model.encode_slide(x2d.numpy())
    assert torch.equal(out_np["embeddings"], out2d["embeddings"])

    # Batched B > 1 input + raw attention.
    xb = torch.randn(3, 8, cfg["embedding_dim"])
    out_batch = model.encode_slide(xb, return_raw_attention=True)
    check_slide_encoder(out_batch)
    assert out_batch["embeddings"].shape == (3, cfg["hidden_dim"])
    assert out_batch["raw_attention"].shape == (3, 8, 1, cfg["n_heads"])
    assert out_batch["embeddings"].cpu().numpy().shape == (3, cfg["hidden_dim"])
    assert out_batch["raw_attention"].cpu().numpy().shape == (3, 8, 1, cfg["n_heads"])

    # Direct .pt file path with sibling config.json.
    model_from_file = THREADS(model_path=ckpt_path)
    out_file = model_from_file.encode_slide(x3d)
    assert torch.equal(out_file["embeddings"], out3d["embeddings"])


def test_threads_fallback_to_default_config(tmp_path) -> None:
    """Both file and directory model_path fall back to _DEFAULT_CONFIG without config.json."""
    _, ckpt_path = _write_synthetic_checkpoint(
        tmp_path, cfg=_DEFAULT_CONFIG, write_config=False
    )

    x = np.random.default_rng(0).standard_normal((4, 768)).astype(np.float32)

    model_from_dir = THREADS(model_path=tmp_path)
    out_dir = model_from_dir.encode_slide(x)
    check_slide_encoder(out_dir)
    assert out_dir["embeddings"].shape == (1, 1024)

    model_from_file = THREADS(model_path=ckpt_path)
    out_file = model_from_file.encode_slide(x)
    check_slide_encoder(out_file)
    assert torch.equal(out_file["embeddings"], out_dir["embeddings"])
