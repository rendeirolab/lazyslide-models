from __future__ import annotations

import contextlib
import importlib.util
import sys
import warnings
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch

from lazyslide_models._model_registry import register
from lazyslide_models._utils import find_stack_level, hf_access
from lazyslide_models.base import (
    DecisionModel,
    DecisionResult,
    InputConstraint,
    ModelTask,
    Question,
    QuestionPrimitive,
)

REPO_ID = "Cristiandieti/PathJev-P"
DEFAULT_REVISION = "bf5e8d2ad46208a067cdc7574e62cec83084f323"
DEFAULT_BASE_MODEL = "google/medgemma-1.5-4b-it"
DEFAULT_BASE_REVISION = "91850547d9f0b2fdd21aa7c5f4f3d1a8a52c243b"


def _load_pathjev_infer_module(local_dir: Path):
    """Load the upstream ``pathjev_infer`` module from a local snapshot directory."""
    pkg_init = local_dir / "pathjev_infer" / "__init__.py"
    single_file = local_dir / "pathjev_infer.py"
    if pkg_init.exists():
        module_path = pkg_init
        submodule_locations = [str(local_dir / "pathjev_infer")]
    elif single_file.exists():
        module_path = single_file
        submodule_locations = None
    else:
        raise FileNotFoundError(
            f"Could not find 'pathjev_infer' in {local_dir}. "
            f"Ensure {REPO_ID} was downloaded completely."
        )

    module_name = "_lazyslide_pathjev_infer"
    spec = importlib.util.spec_from_file_location(
        module_name,
        module_path,
        submodule_search_locations=submodule_locations,
    )
    if spec is None or spec.loader is None:
        raise ImportError(f"Failed to build import spec for {module_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    try:
        spec.loader.exec_module(module)
    except Exception:
        sys.modules.pop(module_name, None)
        raise
    return module


def _array_to_uint8_hwc(arr: np.ndarray) -> np.ndarray:
    """Convert an HWC numpy array (``uint8`` or float in ``[0, 1]``) to ``uint8``."""
    if arr.dtype == np.uint8:
        return arr
    if np.issubdtype(arr.dtype, np.floating):
        if arr.size == 0:
            return arr.astype(np.uint8)
        if not np.isfinite(arr).all():
            raise ValueError("Floating-point image contains non-finite values.")
        lo, hi = float(arr.min()), float(arr.max())
        # Allow minor overshoot from bicubic interpolation on [0, 1] float images,
        # but reject [0, 255] floats or ImageNet-normalized tensors.
        if lo < -0.05 or hi > 1.05:
            raise ValueError(
                "Floating-point images must be scaled to [0, 1] "
                f"(got min={lo:.4g}, max={hi:.4g}); pass uint8 or [0, 1] float images."
            )
        return np.rint(np.clip(arr, 0.0, 1.0) * 255.0).astype(np.uint8)
    raise TypeError(
        f"Expected uint8 or floating-point [0, 1] image, got dtype '{arr.dtype}'."
    )


def _to_pil_images(images: Any) -> list[Any]:
    """Normalize single or batched image inputs into a list of RGB PIL Images."""
    from PIL import Image

    if isinstance(images, Image.Image):
        return [images.convert("RGB")]

    if isinstance(images, (list, tuple)):
        if not images:
            raise ValueError("images sequence must not be empty.")
        if all(isinstance(im, Image.Image) for im in images):
            return [im.convert("RGB") for im in images]
        out: list[Any] = []
        for im in images:
            out.extend(_to_pil_images(im))
        return out

    if isinstance(images, torch.Tensor):
        t = images.detach().cpu()
        if t.is_floating_point():
            t = t.float()
        if t.ndim == 3:
            if t.shape[0] == 3:
                t = t.unsqueeze(0).permute(0, 2, 3, 1)  # (1, H, W, 3)
            elif t.shape[-1] == 3:
                t = t.unsqueeze(0)  # (1, H, W, 3)
            else:
                raise ValueError(
                    f"Expected 3-channel image tensor, got shape {tuple(t.shape)}"
                )
        elif t.ndim == 4:
            if t.shape[0] == 0:
                raise ValueError("images batch must not be empty.")
            if t.shape[1] == 3:
                t = t.permute(0, 2, 3, 1)  # (B, H, W, 3)
            elif t.shape[-1] == 3:
                pass  # already (B, H, W, 3)
            else:
                raise ValueError(
                    f"Expected 3-channel batched image tensor, got shape {tuple(t.shape)}"
                )
        else:
            raise ValueError(
                f"Expected 3-D or 4-D image tensor, got shape {tuple(t.shape)}"
            )
        arr = _array_to_uint8_hwc(t.numpy())
        return [Image.fromarray(frame, mode="RGB") for frame in arr]

    if isinstance(images, np.ndarray):
        arr = images
        if arr.ndim == 3:
            if arr.shape[-1] == 3:
                arr = arr[None, ...]
            elif arr.shape[0] == 3:
                arr = np.transpose(arr, (1, 2, 0))[None, ...]
            else:
                raise ValueError(
                    f"Expected 3-channel numpy image, got shape {tuple(arr.shape)}"
                )
        elif arr.ndim == 4:
            if arr.shape[0] == 0:
                raise ValueError("images batch must not be empty.")
            if arr.shape[-1] == 3:
                pass
            elif arr.shape[1] == 3:
                arr = np.transpose(arr, (0, 2, 3, 1))
            else:
                raise ValueError(
                    f"Expected 3-channel batched numpy image, got shape {tuple(arr.shape)}"
                )
        else:
            raise ValueError(
                f"Expected 3-D or 4-D numpy image, got shape {tuple(arr.shape)}"
            )
        arr = _array_to_uint8_hwc(arr)
        return [Image.fromarray(frame, mode="RGB") for frame in arr]

    raise TypeError(
        "PathJevP expects a PIL Image, list of PIL Images, numpy array, or "
        f"torch.Tensor, got {type(images).__name__}"
    )


@register(
    key="pathjev-p",
    task=ModelTask.decision,
    is_gated=True,
    license="Health AI Developer Foundations (non-commercial research)",
    license_url="https://developers.google.com/health-ai-developer-foundations/terms",
    description=(
        "Decision-native vision-language model for histopathology patches "
        "(MedGemma-1.5-4B with LoRA adapters and a single-pass decision head)."
    ),
    commercial=False,
    github_url="https://github.com/CosmoIknosLab/PathJev",
    hf_url="https://huggingface.co/Cristiandieti/PathJev-P",
    paper_url="https://arxiv.org/abs/2610.32478",
    bib_key="Tommasino2026-pathjev",
    param_size="4B",
    input_constraint=InputConstraint(min=224),
)
class PathJevP(DecisionModel):
    """PathJev-P decision-native vision-language model for histopathology.

    Built on ``google/medgemma-1.5-4b-it`` with rank-16 LoRA adapters and a
    compact decision head. Given one or more H&E patches and runtime-defined
    typed questions (:class:`Choice`, :class:`YesNo`, :class:`Score`), it
    scores all candidates in a single forward pass per image without generating
    free text.

    Requires accepting the MedGemma HAI-DEF terms on Hugging Face and
    authenticating before first use. Optional dependencies ``peft``,
    ``accelerate``, and ``pillow`` (plus ``bitsandbytes`` for 4-bit CUDA
    inference) must be installed.

    Parameters
    ----------
    model_path : str or Path, optional
        Local directory containing the downloaded ``PathJev-P`` adapter and
        ``medjev_head.safetensors``. When omitted, downloads from Hugging Face.
    base_model : str, default: "google/medgemma-1.5-4b-it"
        Hugging Face model ID or local path for the MedGemma backbone.
    device : str, optional
        Target device (e.g. ``"cuda:0"`` or ``"cpu"``). Defaults to ``"cuda:0"``
        when CUDA is available, otherwise ``"cpu"``.
    four_bit : bool, optional
        Whether to load the backbone in 4-bit NF4 quantization via
        ``bitsandbytes``. Defaults to ``True`` on CUDA and ``False`` on CPU.
    token : str, optional
        Hugging Face access token for gated model download.
    revision : str, optional
        Pinned Hugging Face commit SHA or revision for ``Cristiandieti/PathJev-P``.
        Defaults to the verified commit SHA in :data:`DEFAULT_REVISION`.
    base_revision : str, optional
        Pinned Hugging Face commit SHA or revision for ``base_model``. Defaults
        to :data:`DEFAULT_BASE_REVISION` when using :data:`DEFAULT_BASE_MODEL`.

    Examples
    --------
    .. code-block:: python

        from lazyslide_models import Choice, YesNo
        from lazyslide_models.decision import PathJevP

        model = PathJevP()
        results = model.decide(
            tile_batch,
            {
                "gleason": Choice(
                    "Which Gleason pattern predominates in this prostate tissue?",
                    {
                        "benign": "benign (non-cancerous) prostate tissue",
                        "gp3": "Gleason pattern 3 carcinoma",
                        "gp4": "Gleason pattern 4 carcinoma",
                        "gp5": "Gleason pattern 5 carcinoma",
                    },
                    allow_other=True,
                ),
                "necrosis": YesNo("Is tumor necrosis present in this tile?"),
            },
        )
    """

    input_type = "image"
    supported_primitives = frozenset(
        {
            QuestionPrimitive.choice,
            QuestionPrimitive.yes_no,
            QuestionPrimitive.score,
        }
    )
    supports_multi_question = True

    def __init__(
        self,
        model_path: str | Path | None = None,
        base_model: str = DEFAULT_BASE_MODEL,
        device: str | torch.device | None = None,
        four_bit: bool | None = None,
        token: str | None = None,
        revision: str | None = DEFAULT_REVISION,
        base_revision: str | None = None,
    ):
        missing = [
            pkg
            for pkg in ("peft", "accelerate", "PIL")
            if importlib.util.find_spec(pkg) is None
        ]
        resolved_device_obj = (
            torch.device(device)
            if device is not None
            else torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        )
        resolved_device = str(resolved_device_obj)
        resolved_four_bit = (
            four_bit if four_bit is not None else (resolved_device_obj.type == "cuda")
        )
        if resolved_four_bit and importlib.util.find_spec("bitsandbytes") is None:
            missing.append("bitsandbytes")

        if missing:
            pip_names = ["pillow" if p == "PIL" else p for p in missing]
            raise ImportError(
                "To use PathJevP, install the required optional dependencies: "
                f"`pip install {' '.join(pip_names)}`"
            )

        from huggingface_hub import snapshot_download

        if model_path is not None:
            local_dir = Path(model_path)
        else:
            with hf_access(REPO_ID):
                local_dir = Path(
                    snapshot_download(REPO_ID, revision=revision, token=token)
                )

        resolved_base_revision = (
            base_revision
            if base_revision is not None
            else (DEFAULT_BASE_REVISION if base_model == DEFAULT_BASE_MODEL else None)
        )
        if not Path(base_model).exists() and resolved_base_revision is not None:
            with hf_access(base_model):
                resolved_base: str | Path = snapshot_download(
                    base_model, revision=resolved_base_revision, token=token
                )
        else:
            resolved_base = base_model

        infer_mod = _load_pathjev_infer_module(local_dir)
        with hf_access(base_model):
            self._pathjev = infer_mod.PathJev.load(
                local_dir,
                base=str(resolved_base),
                device=resolved_device,
                four_bit=resolved_four_bit,
                token=token,
            )

        self._four_bit = resolved_four_bit
        self._device = resolved_device
        # Expose the underlying nn.Module for eval-mode / parameter inspection.
        self.model = getattr(
            self._pathjev,
            "backbone",
            getattr(self._pathjev, "model", self._pathjev),
        )
        if isinstance(self.model, torch.nn.Module):
            self.model.eval()
        head = getattr(self._pathjev, "head", None)
        if isinstance(head, torch.nn.Module):
            head.eval()

    def to(self, device):
        target = torch.device(device)
        if self._four_bit:
            # 4-bit bitsandbytes models cannot be moved with `.to(device)`.
            current = torch.device(self._device)
            if target == current or (
                target.type == current.type and target.index is None
            ):
                return self
            if target.type == "cpu":
                warnings.warn(
                    f"4-bit quantized PathJevP cannot be moved from '{self._device}' "
                    "to 'cpu'; leaving weights on the current device. Instantiate "
                    "PathJevP(device='cpu', four_bit=False) for CPU execution.",
                    UserWarning,
                    stacklevel=find_stack_level(),
                )
                return self
            raise RuntimeError(
                f"Cannot move 4-bit quantized PathJevP from '{self._device}' to "
                f"'{device}'. Instantiate PathJevP(device='{device}', four_bit=False) "
                "for non-CUDA devices or a different GPU."
            )

        if isinstance(self.model, torch.nn.Module):
            self.model.to(target)
        head = getattr(self._pathjev, "head", None)
        if isinstance(head, torch.nn.Module):
            head.to(target)
        if hasattr(self._pathjev, "device"):
            self._pathjev.device = str(target)
        self._device = str(target)
        return self

    def get_transform(self):
        """Return a DataLoader-safe uint8 resize transform to 896x896."""
        from torchvision.transforms import InterpolationMode
        from torchvision.transforms.v2 import Compose, Resize, ToImage

        return Compose(
            [
                ToImage(),
                Resize(
                    (896, 896),
                    interpolation=InterpolationMode.BICUBIC,
                    antialias=True,
                ),
            ]
        )

    @torch.inference_mode()
    def decide(
        self,
        images: Any,
        questions: Question | Sequence[Question] | Mapping[str, Question],
        *,
        modality: str = "H&E histopathology",
        **kwargs: Any,
    ) -> dict[str, DecisionResult]:
        """Score one or more typed questions on a tile or batch of tiles.

        Parameters
        ----------
        images : PIL.Image, list of PIL.Image, np.ndarray, or torch.Tensor
            Single tile or batch of tiles (``[B, 3, H, W]`` or ``[B, H, W, 3]``).
        questions : Question, sequence of Question, or mapping of str -> Question
            One or more :class:`Choice`, :class:`YesNo`, or :class:`Score`
            questions. All questions are evaluated in a single forward pass per
            image.
        modality : str, default: "H&E histopathology"
            Modality header passed to PathJev-P.

        Returns
        -------
        dict[str, DecisionResult]
            Mapping from question name to batched :class:`DecisionResult`.
        """
        if kwargs:
            unexpected = ", ".join(sorted(kwargs))
            raise TypeError(
                f"PathJevP.decide() got unexpected keyword argument(s): {unexpected}"
            )
        named_questions = self.validate_questions(questions)
        pil_images = _to_pil_images(images)

        query_payload: list[dict[str, Any]] = []
        option_orders: list[tuple[str, ...]] = []
        for q in named_questions.values():
            choice_q = self.lower_to_choice(q)
            opts = choice_q.normalized_options(include_other=True)
            option_orders.append(tuple(opts.keys()))
            query_payload.append(
                {
                    "instructions": choice_q.prompt,
                    "candidates": [
                        {"id": opt_id, "text": desc} for opt_id, desc in opts.items()
                    ],
                }
            )

        # PathJev-P evaluates all questions for a single image in one forward pass.
        # Per-question `allow_other` is already embedded in `candidates`, so pass
        # `add_other=False` to avoid appending `"other"` to YesNo/Score questions.
        # Upstream `PathJev.predict` only enables autocast for `"cuda"` / `"cpu"`,
        # leaving MPS tensors un-autocasted (mixed bf16 backbone + fp32 head/LoRA),
        # which aborts in MPSNDArrayMatrixMultiplication. Enable MPS autocast here.
        device_type = torch.device(self._device).type
        autocast_dtype = getattr(self._pathjev, "dtype", None) or torch.bfloat16
        autocast_ctx = (
            torch.autocast("mps", dtype=autocast_dtype)
            if device_type == "mps"
            else contextlib.nullcontext()
        )
        with autocast_ctx:
            per_image_outputs = [
                self._pathjev.predict(
                    pil_img, query_payload, modality=modality, add_other=False
                )
                for pil_img in pil_images
            ]

        results: dict[str, DecisionResult] = {}
        for q_idx, ((name, orig_q), opt_ids) in enumerate(
            zip(named_questions.items(), option_orders, strict=True)
        ):
            probs = np.asarray(
                [
                    [float(img_out[q_idx][opt_id]) for opt_id in opt_ids]
                    for img_out in per_image_outputs
                ],
                dtype=np.float32,
            )
            results[name] = self.unpack_choice_probs(orig_q, probs, opt_ids)

        return results
