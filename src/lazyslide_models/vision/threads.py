from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from lazyslide_models._model_registry import register
from lazyslide_models._utils import hf_access
from lazyslide_models.base import ModelTask, SlideEncodeOutput, SlideEncoderModel

_DEFAULT_CONFIG: dict[str, Any] = {
    "wsi_encoder": "abmil_mh",
    "hidden_dim": 1024,
    "embedding_dim": 768,
    "precision": "bf16",
    "num_wsi_embedder_hidden_layers": 2,
    "n_heads": 2,
    "activation": "softmax",
}

_PRECISION_MAP: dict[str, torch.dtype] = {
    "float32": torch.float32,
    "fp32": torch.float32,
    "float16": torch.float16,
    "fp16": torch.float16,
    "bfloat16": torch.bfloat16,
    "bf16": torch.bfloat16,
}


def _build_block(
    in_dim: int, out_dim: int, dropout: float, activation: nn.Module
) -> list[nn.Module]:
    return [
        nn.Linear(in_features=in_dim, out_features=out_dim),
        nn.LayerNorm(out_dim),
        activation,
        nn.Dropout(dropout),
    ]


class _BatchedABMIL(nn.Module):
    """Gated attention network supporting batched inputs (from mahmoodlab/threadsmodel)."""

    def __init__(
        self,
        input_dim: int = 1024,
        hidden_dim: int = 256,
        dropout: bool = False,
        n_classes: int = 1,
        activation: str = "softmax",
        **kwargs,
    ):
        super().__init__()
        self.activation = activation
        attention_a: list[nn.Module] = [nn.Linear(input_dim, hidden_dim), nn.Tanh()]
        attention_b: list[nn.Module] = [nn.Linear(input_dim, hidden_dim), nn.Sigmoid()]
        if dropout:
            attention_a.append(nn.Dropout(0.25))
            attention_b.append(nn.Dropout(0.25))
        self.attention_a = nn.Sequential(*attention_a)
        self.attention_b = nn.Sequential(*attention_b)
        self.attention_c = nn.Linear(hidden_dim, n_classes)

    def forward(
        self, x: torch.Tensor, return_raw_attention: bool = False
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        a = self.attention_a(x)
        b = self.attention_b(x)
        raw_attn = self.attention_c(a.mul(b))

        if self.activation == "softmax":
            activated = F.softmax(raw_attn, dim=1)
        elif self.activation == "leaky_relu":
            activated = F.leaky_relu(raw_attn)
        elif self.activation == "relu":
            activated = F.relu(raw_attn)
        elif self.activation == "sigmoid":
            activated = torch.sigmoid(raw_attn)
        else:
            raise NotImplementedError(
                f"Unsupported attention activation: {self.activation}"
            )

        if return_raw_attention:
            return activated, raw_attn
        return activated


class _ABMILEmbedderMH(nn.Module):
    """Multi-head ABMIL slide embedder (from mahmoodlab/threadsmodel)."""

    def __init__(self, pre_attention_params: dict, attention_params: dict):
        super().__init__()
        self.n_heads: int = attention_params["params"]["n_heads"]

        layers: list[nn.Module] = []
        layers.extend(
            _build_block(
                in_dim=pre_attention_params["input_dim"],
                out_dim=pre_attention_params["hidden_dim"],
                dropout=0.1,
                activation=nn.GELU(),
            )
        )
        for _ in range(pre_attention_params["num_hidden_layers"]):
            layers.extend(
                _build_block(
                    in_dim=pre_attention_params["hidden_dim"],
                    out_dim=pre_attention_params["hidden_dim"],
                    dropout=0.1,
                    activation=nn.GELU(),
                )
            )
        layers.extend(
            _build_block(
                in_dim=pre_attention_params["hidden_dim"],
                out_dim=pre_attention_params["hidden_dim"] * self.n_heads,
                dropout=0.1,
                activation=nn.GELU(),
            )
        )
        self.pre_attn = nn.Sequential(*layers)

        if attention_params["model"] != "ABMIL":
            raise NotImplementedError(
                f"Attention model '{attention_params['model']}' not implemented."
            )
        self.attn = nn.ModuleList(
            [_BatchedABMIL(**attention_params["params"]) for _ in range(self.n_heads)]
        )
        self.proj_multihead = nn.Linear(
            in_features=pre_attention_params["hidden_dim"] * self.n_heads,
            out_features=pre_attention_params["hidden_dim"],
        )

    def forward(
        self, x: torch.Tensor, return_raw_attention: bool = False
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        embeddings = self.pre_attn(x)
        b, n, _ = embeddings.shape
        embeddings = embeddings.view(b, n, -1, self.n_heads)

        attention = []
        raw_attention = []
        for i, attn_net in enumerate(self.attn):
            c_attn, c_raw = attn_net(embeddings[:, :, :, i], return_raw_attention=True)
            attention.append(c_attn)
            raw_attention.append(c_raw)

        attention_t = torch.stack(attention, dim=-1)
        raw_attention_t = torch.stack(raw_attention, dim=-1)

        slide_embeddings = torch.sum(embeddings * attention_t, dim=1)
        slide_embeddings = slide_embeddings.reshape(b, -1)
        slide_embeddings = self.proj_multihead(slide_embeddings)

        if return_raw_attention:
            return slide_embeddings, raw_attention_t
        return slide_embeddings


class _ThreadsModel(nn.Module):
    """THREADS slide encoder architecture matching ``MahmoodLab/threads`` state dict."""

    def __init__(self, config: dict[str, Any]):
        super().__init__()
        self.config = config
        wsi_encoder = config["wsi_encoder"]
        if wsi_encoder != "abmil_mh":
            raise NotImplementedError(f"WSI encoder '{wsi_encoder}' not implemented.")

        n_heads = config["n_heads"]
        if n_heads is None or n_heads <= 1:
            raise ValueError("ABMIL_MH requires n_heads > 1.")

        pre_params = {
            "input_dim": config["embedding_dim"],
            "hidden_dim": config["hidden_dim"],
            "num_hidden_layers": config["num_wsi_embedder_hidden_layers"],
        }
        attention_params = {
            "model": "ABMIL",
            "params": {
                "input_dim": config["hidden_dim"],
                "hidden_dim": config["hidden_dim"],
                "dropout": True,
                "activation": config["activation"],
                "n_heads": n_heads,
                "n_classes": 1,
            },
        }
        self.wsi_embedder = nn.ModuleDict(
            {
                "wsi": nn.ModuleDict(
                    {
                        "embedder": _ABMILEmbedderMH(
                            pre_attention_params=pre_params,
                            attention_params=attention_params,
                        )
                    }
                )
            }
        )

    def forward(
        self, patch_features: torch.Tensor, return_raw_attention: bool = False
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        embedder = self.wsi_embedder["wsi"]["embedder"]
        return embedder(patch_features, return_raw_attention=return_raw_attention)


class ThreadsSlideEncodeOutput(SlideEncodeOutput, total=False):
    """THREADS slide-encoder output.

    Adds an optional ``raw_attention`` field of shape ``[B, N, 1, 2]`` when
    ``return_raw_attention=True`` is passed to :meth:`THREADS.encode_slide`.
    """

    raw_attention: Any  # torch.Tensor [B, N, 1, 2]


@register(
    key="threads",
    is_gated=True,
    task=ModelTask.slide_encoder,
    license="CC-BY-NC-ND-4.0",
    description=(
        "Molecular-driven foundation model for H&E whole-slide representation learning"
    ),
    commercial=False,
    hf_url="https://huggingface.co/MahmoodLab/threads",
    github_url="https://github.com/mahmoodlab/threadsmodel",
    paper_url="https://doi.org/10.1038/s43018-026-01252-w",
    bib_key="Vaidya2026-th",
    param_size="11.3M",
    encode_dim=1024,
    vision_encoder="conch_v1.5",
)
class THREADS(SlideEncoderModel):
    """THREADS H&E whole-slide encoder.

    Expects 768-dimensional ``conch_v1.5`` patch embeddings extracted from
    non-overlapping 512 x 512 px tiles at 20x magnification (0.5 mpp) and
    produces a 1,024-dimensional slide embedding.
    """

    _hf_hub_id = "MahmoodLab/threads"

    def __init__(self, model_path=None, token=None):
        if model_path is None:
            from huggingface_hub import hf_hub_download

            with hf_access(self._hf_hub_id):
                cfg_path = Path(
                    hf_hub_download(
                        self._hf_hub_id, filename="config.json", token=token
                    )
                )
                ckpt_path = Path(
                    hf_hub_download(
                        self._hf_hub_id, filename="threads_model.pt", token=token
                    )
                )
        else:
            path = Path(model_path)
            if path.is_dir():
                ckpt_path = path / "threads_model.pt"
                candidate_cfg = path / "config.json"
            else:
                ckpt_path = path
                candidate_cfg = path.with_name("config.json")
            cfg_path = candidate_cfg if candidate_cfg.exists() else None

        if cfg_path is not None:
            with open(cfg_path, encoding="utf-8") as f:
                config = json.load(f)
        else:
            config = dict(_DEFAULT_CONFIG)

        precision_name = config.get("precision", "bf16")
        if precision_name not in _PRECISION_MAP:
            raise ValueError(f"Unsupported precision: {precision_name}")
        self.precision: torch.dtype = _PRECISION_MAP[precision_name]

        self.model = _ThreadsModel(config=config)
        state_dict = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        state_dict = {
            k.removeprefix("module."): v
            for k, v in state_dict.items()
            if "molecular_encoders" not in k
        }
        self.model.load_state_dict(state_dict, strict=True)
        self.model.eval()

    @torch.inference_mode()
    def encode_slide(
        self,
        embeddings: torch.Tensor,
        coords=None,
        return_raw_attention: bool = False,
        **kwargs,
    ) -> ThreadsSlideEncodeOutput:
        """Encode CONCH v1.5 patch features into a 1,024-d slide embedding.

        Parameters
        ----------
        embeddings : torch.Tensor
            Patch features of shape ``[N, 768]`` or ``[B, N, 768]``.
        coords : torch.Tensor, optional
            Unused; accepted for :class:`SlideEncoderModel` compatibility.
        return_raw_attention : bool, default: False
            If ``True``, also return pre-softmax attention scores under
            ``"raw_attention"`` with shape ``[B, N, 1, 2]``.

        Returns
        -------
        ThreadsSlideEncodeOutput
            Dictionary with ``"embeddings"`` of shape ``[B, 1024]`` (and
            ``"raw_attention"`` when ``return_raw_attention=True``).
        """
        param = next(self.model.parameters())
        embeddings = torch.as_tensor(embeddings).to(
            device=param.device, dtype=param.dtype
        )
        if embeddings.ndim == 2:
            embeddings = embeddings.unsqueeze(0)

        if param.device.type == "cuda" and self.precision in (
            torch.bfloat16,
            torch.float16,
        ):
            with torch.autocast("cuda", dtype=self.precision):
                out = self.model(embeddings, return_raw_attention=return_raw_attention)
        else:
            out = self.model(embeddings, return_raw_attention=return_raw_attention)

        if return_raw_attention:
            slide_embeddings, raw_attention = out
            return {
                "embeddings": slide_embeddings.float(),
                "raw_attention": raw_attention.float(),
            }
        return {"embeddings": out.float()}
