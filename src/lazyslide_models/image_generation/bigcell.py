from __future__ import annotations

from importlib import import_module
from importlib.util import find_spec
from pathlib import Path
from typing import Literal

import torch

from lazyslide_models._model_registry import register
from lazyslide_models._utils import hf_access
from lazyslide_models.base import ImageGenerationModel, ModelTask

BigCellVariant = Literal["bigcell-256", "bigcell-1024", "bigcell-2048"]


@register(
    key="bigcell",
    task=ModelTask.image_generation,
    is_gated=False,
    license="CC-BY-NC-ND-4.0",
    description=(
        "A flow-matching transformer for generating gigapixel histopathology "
        "whole-slide images conditioned on UNI-2 embeddings"
    ),
    commercial=False,
    hf_url="https://huggingface.co/StonyBrook-CVLab/BigCell",
    github_url="https://github.com/cvlab-stonybrook/BigCell",
    paper_url="https://arxiv.org/abs/2610.14261",
    bib_key="Yellapragada2026-bc",
    param_size="845M",
)
class BigCell(ImageGenerationModel):
    """BigCell flow-matching histopathology image generator.

    Generates 20x H&E histopathology images from a dense grid of UNI-2h
    embeddings (one 1536-d token per 256x256 px) or unconditionally using the
    model's learned null embedding.

    Parameters
    ----------
    variant : {'bigcell-256', 'bigcell-1024', 'bigcell-2048'}, default: 'bigcell-256'
        Model checkpoint from ``StonyBrook-CVLab/BigCell``. ``bigcell-256``
        generates native 256x256 tiles (1x1 UNI-2 token), ``bigcell-1024``
        generates 1024x1024 tiles (4x4 tokens), and ``bigcell-2048`` is the
        final 2048x2048 paper model (8x8 tokens, recommended on CUDA with
        ``torch_dtype=torch.bfloat16``). Larger grids are handled
        automatically via sliding-window denoising.
    model_path : str or Path, optional
        Local path to a downloaded BigCell variant directory. When provided,
        ``variant`` is ignored and no weights are downloaded from
        ``StonyBrook-CVLab/BigCell``.
    vae_path : str or Path, optional
        HuggingFace repo ID or local directory for the FLUX.2 VAE
        (``AutoencoderKLFlux2``). May point either to a local FLUX.2 repo root
        containing a ``vae/`` subdirectory or directly to the ``vae/``
        directory. Defaults to ``black-forest-labs/FLUX.2-klein-4B`` (ungated
        Apache 2.0 release of the FLUX.2 VAE); ``black-forest-labs/FLUX.2-dev``
        can also be passed when authorized.
    torch_dtype : torch.dtype, default: torch.float32
        Weight precision for the transformer and VAE. Use ``torch.bfloat16``
        on CUDA for faster inference and lower memory usage.
    token : str, optional
        HuggingFace authentication token (only needed when passing a gated
        ``vae_path`` such as ``black-forest-labs/FLUX.2-dev``).
    """

    REPO_ID = "StonyBrook-CVLab/BigCell"
    DEFAULT_VAE_REPO = "black-forest-labs/FLUX.2-klein-4B"
    VARIANTS: tuple[BigCellVariant, ...] = (
        "bigcell-256",
        "bigcell-1024",
        "bigcell-2048",
    )

    def __init__(
        self,
        variant: BigCellVariant = "bigcell-256",
        model_path: str | Path | None = None,
        vae_path: str | Path | None = None,
        torch_dtype: torch.dtype = torch.float32,
        token: str | None = None,
    ):
        if model_path is None and variant not in self.VARIANTS:
            raise ValueError(
                f"Unknown BigCell variant '{variant}'. Expected one of {self.VARIANTS}."
            )

        if find_spec("diffusers") is None:
            raise ModuleNotFoundError(
                "Please install diffusers>=0.36 to use BigCell: "
                "`pip install 'diffusers>=0.36'`"
            )

        diffusers = import_module("diffusers")
        if not hasattr(diffusers, "AutoencoderKLFlux2"):
            raise ImportError(
                "BigCell requires diffusers>=0.36 (AutoencoderKLFlux2 not found). "
                "Upgrade with: `pip install -U 'diffusers>=0.36'`"
            )

        AutoencoderKLFlux2 = diffusers.AutoencoderKLFlux2
        DiffusionPipeline = diffusers.DiffusionPipeline

        self.variant = None if model_path is not None else variant

        vae_source = str(vae_path) if vae_path is not None else self.DEFAULT_VAE_REPO
        vae_source_path = Path(vae_source)
        vae_kwargs: dict = {"torch_dtype": torch_dtype}
        if not vae_source_path.exists() or (vae_source_path / "vae").is_dir():
            vae_kwargs["subfolder"] = "vae"
        if token is not None:
            vae_kwargs["token"] = token

        with hf_access(vae_source):
            vae = AutoencoderKLFlux2.from_pretrained(vae_source, **vae_kwargs)

        if model_path is not None:
            pipeline_path = str(model_path)
        else:
            from huggingface_hub import snapshot_download

            with hf_access(self.REPO_ID):
                snapshot_dir = snapshot_download(
                    self.REPO_ID,
                    allow_patterns=f"{variant}/*",
                    token=token,
                )
            pipeline_path = str(Path(snapshot_dir) / variant)

        self.model = DiffusionPipeline.from_pretrained(
            pipeline_path,
            vae=vae,
            custom_pipeline=pipeline_path,
            trust_remote_code=True,
            torch_dtype=torch_dtype,
        )

    def generate(self, batch_size: int = 1, **kwargs):
        """Generate unconditional histopathology tiles using the learned null embedding."""
        opts = {
            "uni_embeds": self.model.get_unconditional_embedding(batch_size),
            "num_inference_steps": 20,
            "guidance_scale": 1.0,  # No guidance for unconditional
        }
        opts.update(kwargs)
        out = self.model(**opts)
        return out[0] if isinstance(out, tuple) else out["images"]

    def generate_conditionally(self, uni_embeds, **kwargs):
        """Generate histopathology images conditioned on a UNI-2h embedding grid.

        Parameters
        ----------
        uni_embeds : torch.Tensor
            UNI-2h embeddings of shape ``(B, Hg, Wg, 1536)`` or native tile
            tokens of shape ``(B, T, 1536)``. Output resolution is
            ``(256 * Hg) x (256 * Wg)`` pixels.
        **kwargs
            Forwarded to ``BigCellPipeline.__call__`` (e.g.
            ``num_inference_steps``, ``guidance_scale``, ``top_r``,
            ``stride``, ``window_sigma``, ``generator``, ``output_type``).
        """
        opts = {
            "uni_embeds": uni_embeds,
            "num_inference_steps": 20,
            "guidance_scale": 2.0,
        }
        opts.update(kwargs)
        out = self.model(**opts)
        return out[0] if isinstance(out, tuple) else out["images"]
