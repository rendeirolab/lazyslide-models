from __future__ import annotations

import math
import numbers
from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import Enum
from typing import (
    TYPE_CHECKING,
    Any,
    ClassVar,
    Literal,
    NamedTuple,
    Protocol,
    Self,
    TypedDict,
    runtime_checkable,
)

import numpy as np
import torch
from torch.utils.flop_counter import FlopCounterMode

from ._repr import model_repr_html
from ._utils import get_default_transform, hf_access

if TYPE_CHECKING:
    from numpy.typing import ArrayLike


class ModelTask(Enum):
    vision = "vision"
    segmentation = "segmentation"
    multimodal = "multimodal"
    slide_encoder = "slide_encoder"
    tile_prediction = "tile_prediction"
    feature_prediction = "feature_prediction"
    style_transfer = "style_transfer"
    cv_feature = "cv_feature"
    image_generation = "image_generation"
    decision = "decision"


class QuestionPrimitive(str, Enum):
    """Typed question primitives supported by decision models."""

    choice = "choice"
    yes_no = "yes_no"
    score = "score"


OTHER_OPTION_ID = "other"
OTHER_OPTION_TEXT = "other tissue / none of these"


@dataclass(frozen=True)
class Question:
    """Base class for typed decision-model questions.

    All subclasses are frozen and hashable so models can cache compiled prompts
    or tokenized candidate blocks by question instance.
    """

    prompt: str
    name: str | None = field(default=None, kw_only=True)
    primitive: ClassVar[QuestionPrimitive]

    def __post_init__(self) -> None:
        if type(self) is Question:
            raise TypeError(
                "Question cannot be instantiated directly; use Choice, YesNo, or Score."
            )
        if not isinstance(self.prompt, str) or not self.prompt.strip():
            raise ValueError("Question prompt must be a non-empty string.")
        if self.name is not None and (
            not isinstance(self.name, str) or not self.name.strip()
        ):
            raise ValueError("Question name must be a non-empty string or None.")

    def to_dict(self) -> dict[str, Any]:
        """Serialize to JSON/HDF5-safe metadata primitives."""
        return {
            "primitive": self.primitive.value,
            "prompt": self.prompt,
            "name": self.name,
        }


@dataclass(frozen=True)
class Choice(Question):
    """Categorical selection over a runtime-defined candidate set.

    Parameters
    ----------
    prompt : str
        Question or instruction presented to the decision model.
    options : Sequence[str] or Mapping[str, str]
        Candidate options, either as a sequence of option labels (used as both
        ID and description) or a mapping of ``{option_id: description}``.
    allow_other : bool, default: False
        When ``True``, appends a reserved ``"other"`` (none-of-these) option.
    name : str, optional
        Optional identifier used to key results when passing a list of questions.
    """

    options: tuple[tuple[str, str], ...]
    allow_other: bool = False
    primitive: ClassVar[QuestionPrimitive] = QuestionPrimitive.choice

    if TYPE_CHECKING:

        def __init__(
            self,
            prompt: str,
            options: Sequence[str | tuple[str, str]] | Mapping[str, str],
            allow_other: bool = False,
            *,
            name: str | None = None,
        ) -> None: ...

    def __post_init__(self) -> None:
        super().__post_init__()
        raw = self.options
        pairs: list[tuple[str, str]] = []
        if isinstance(raw, Mapping):
            for k, v in raw.items():
                if not isinstance(k, str) or not k.strip():
                    raise ValueError(
                        f"Choice option id must be a non-empty str, got {k!r}"
                    )
                if not isinstance(v, str) or not v.strip():
                    raise ValueError(
                        f"Choice option description for {k!r} must be a non-empty str"
                    )
                pairs.append((k, v))
        elif isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)):
            for item in raw:
                if (
                    isinstance(item, tuple)
                    and len(item) == 2
                    and isinstance(item[0], str)
                    and isinstance(item[1], str)
                ):
                    k, v = item
                elif isinstance(item, str):
                    k, v = item, item
                else:
                    raise TypeError(
                        "Choice options must be strings, (id, description) pairs, "
                        f"or a mapping, got {type(item).__name__}"
                    )
                if not k.strip() or not v.strip():
                    raise ValueError(
                        "Choice option ids and descriptions must be non-empty."
                    )
                pairs.append((k, v))
        else:
            raise TypeError(
                "Choice options must be a sequence of strings or a mapping, "
                f"got {type(raw).__name__}"
            )

        min_options = 1 if self.allow_other else 2
        if len(pairs) < min_options:
            raise ValueError(
                f"Choice requires at least {min_options} option(s), got {len(pairs)}."
            )

        ids = [k for k, _ in pairs]
        if len(set(ids)) != len(ids):
            raise ValueError("Choice option ids must be unique.")

        if self.allow_other and any(k.lower() == OTHER_OPTION_ID for k in ids):
            raise ValueError(
                f"Option id {OTHER_OPTION_ID!r} is reserved when allow_other=True."
            )

        object.__setattr__(self, "options", tuple(pairs))

    def normalized_options(self, *, include_other: bool = False) -> dict[str, str]:
        """Return ``{option_id: description}`` in declared order."""
        opts = dict(self.options)
        if include_other and self.allow_other:
            opts[OTHER_OPTION_ID] = OTHER_OPTION_TEXT
        return opts

    def to_dict(self) -> dict[str, Any]:
        data = super().to_dict()
        data["options"] = dict(self.options)
        data["allow_other"] = self.allow_other
        return data


@dataclass(frozen=True)
class YesNo(Question):
    """Binary yes/no (Bernoulli / Noul) decision question."""

    primitive: ClassVar[QuestionPrimitive] = QuestionPrimitive.yes_no


@dataclass(frozen=True)
class Score(Question):
    """Ordinal or numeric rubric scoring question.

    Parameters
    ----------
    prompt : str
        Question or rubric instruction presented to the decision model.
    scale : Sequence[int | float] or Mapping[int | float, str]
        Ordered numeric levels, either as numbers (e.g. ``[0, 1, 2, 3]``) or a
        mapping of ``{score_value: description}`` (e.g. ``{0: "absent", 1: "mild"}``).
    name : str, optional
        Optional identifier used to key results when passing a list of questions.
    """

    scale: tuple[tuple[float, str], ...]
    primitive: ClassVar[QuestionPrimitive] = QuestionPrimitive.score

    if TYPE_CHECKING:

        def __init__(
            self,
            prompt: str,
            scale: Sequence[int | float | tuple[int | float, str]]
            | Mapping[int | float, str],
            *,
            name: str | None = None,
        ) -> None: ...

    def __post_init__(self) -> None:
        super().__post_init__()
        raw = self.scale
        pairs: list[tuple[float, str]] = []
        if isinstance(raw, Mapping):
            for k, v in raw.items():
                if isinstance(k, bool) or not isinstance(k, numbers.Real):
                    raise TypeError(
                        f"Score scale key must be numeric, got {type(k).__name__}"
                    )
                kf = float(k)
                if not math.isfinite(kf):
                    raise ValueError(f"Score scale value must be finite, got {k!r}")
                if not isinstance(v, str) or not v.strip():
                    raise ValueError(
                        f"Score scale description for {k!r} must be a non-empty str"
                    )
                pairs.append((kf, v))
        elif isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)):
            for item in raw:
                if (
                    isinstance(item, tuple)
                    and len(item) == 2
                    and not isinstance(item[0], bool)
                    and isinstance(item[0], numbers.Real)
                    and isinstance(item[1], str)
                ):
                    k, v = float(item[0]), item[1]
                elif not isinstance(item, bool) and isinstance(item, numbers.Real):
                    k = float(item)
                    v = (
                        str(int(k) if k.is_integer() else k)
                        if math.isfinite(k)
                        else str(k)
                    )
                else:
                    raise TypeError(
                        "Score scale must be numeric levels, (value, description) pairs, "
                        f"or a mapping, got {type(item).__name__}"
                    )
                if not math.isfinite(k):
                    raise ValueError(f"Score scale value must be finite, got {item!r}")
                if not v.strip():
                    raise ValueError("Score scale descriptions must be non-empty.")
                pairs.append((k, v))
        else:
            raise TypeError(
                "Score scale must be a sequence of numbers or a mapping, "
                f"got {type(raw).__name__}"
            )

        if len(pairs) < 2:
            raise ValueError(
                f"Score requires at least 2 scale levels, got {len(pairs)}."
            )

        vals = [k for k, _ in pairs]
        if len(set(vals)) != len(vals):
            raise ValueError("Score scale levels must be unique.")

        object.__setattr__(self, "scale", tuple(pairs))

    @property
    def scale_values(self) -> tuple[float, ...]:
        """Numeric score values in declared order."""
        return tuple(v for v, _ in self.scale)

    @property
    def option_ids(self) -> tuple[str, ...]:
        """Canonical string identifiers for each scale level."""
        return tuple(str(int(v) if v.is_integer() else v) for v, _ in self.scale)

    def normalized_scale(self) -> dict[float, str]:
        """Return ``{numeric_level: description}`` in declared order."""
        return dict(self.scale)

    def to_dict(self) -> dict[str, Any]:
        data = super().to_dict()
        # Use string keys so the dict is directly HDF5/JSON serializable.
        data["scale"] = {
            opt_id: desc
            for opt_id, (_, desc) in zip(self.option_ids, self.scale, strict=True)
        }
        data["scale_values"] = list(self.scale_values)
        return data


def _to_float32_numpy(x: Any) -> np.ndarray:
    """Convert array-like or torch.Tensor (including GPU/bfloat16) to float32 ndarray."""
    if isinstance(x, torch.Tensor):
        return x.detach().to(device="cpu", dtype=torch.float32).numpy()
    return np.asarray(x, dtype=np.float32)


def _validate_probs_2d(probs_arr: np.ndarray, *, atol: float = 1e-3) -> None:
    """Ensure ``[B, K]`` probability rows are finite, in ``[0, 1]``, and sum to 1."""
    if not np.isfinite(probs_arr).all():
        raise ValueError("Probabilities must be finite (no NaN or inf).")
    if (probs_arr < -1e-5).any() or (probs_arr > 1.0 + 1e-5).any():
        raise ValueError(
            "Probabilities must lie within [0, 1] "
            f"(got min={float(probs_arr.min()):.4g}, max={float(probs_arr.max()):.4g})."
        )
    if probs_arr.shape[0] > 0:
        row_sums = probs_arr.sum(axis=-1)
        if not np.allclose(row_sums, 1.0, atol=atol):
            raise ValueError(
                f"Probability rows must sum to 1.0 within atol={atol} "
                f"(got min sum={float(row_sums.min()):.4g}, max sum={float(row_sums.max()):.4g})."
            )


@dataclass(frozen=True)
class DecisionResult:
    """Batched decision output for one question across ``B`` inputs.

    Attributes
    ----------
    values : np.ndarray
        Primary decision per item, shape ``[B]``:
        - ``Choice``: argmax option ID (``str``)
        - ``YesNo``: boolean prediction (``P(yes) >= 0.5``)
        - ``Score``: expected numeric score ``sum(s_k * p_k)`` (``float``)
    probs : np.ndarray or None
        Post-activation probabilities, uniformly 2-D ``[B, K]`` for all discrete
        primitives (``Choice``, ``YesNo`` with ``("yes", "no")``, and discrete
        ``Score``). ``None`` only for models returning a continuous scalar score.
    confidence : np.ndarray or None
        Top-label probability ``max(probs, axis=-1)``, shape ``[B]``.
    options : tuple of str or None
        Option IDs matching ``probs`` column order.
    logits : np.ndarray or None
        Optional pre-softmax logits ``[B, K]`` for post-hoc calibration.
    extras : dict
        Optional model-specific metadata.
    """

    values: np.ndarray
    probs: np.ndarray | None
    confidence: np.ndarray | None = None
    options: tuple[str, ...] | None = None
    logits: np.ndarray | None = None
    extras: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_choice_probs(
        cls,
        probs: Any,
        options: Sequence[str],
        *,
        logits: Any = None,
        extras: dict[str, Any] | None = None,
    ) -> DecisionResult:
        """Construct a ``DecisionResult`` from ``[B, K]`` categorical probabilities."""
        opts = tuple(options)
        if not opts:
            raise ValueError("Choice options must not be empty.")
        probs_arr = _to_float32_numpy(probs)
        if probs_arr.ndim == 1:
            probs_arr = probs_arr[None, :]
        if probs_arr.ndim != 2 or probs_arr.shape[1] != len(opts):
            raise ValueError(
                f"Expected probs shape [B, {len(opts)}], got {tuple(probs_arr.shape)}"
            )
        _validate_probs_2d(probs_arr)
        idx = probs_arr.argmax(axis=-1)
        values = np.asarray([opts[i] for i in idx], dtype=object)
        confidence = probs_arr.max(axis=-1)
        logits_arr: np.ndarray | None = None
        if logits is not None:
            logits_arr = _to_float32_numpy(logits)
            if logits_arr.ndim == 1:
                logits_arr = logits_arr[None, :]
            if logits_arr.shape != probs_arr.shape:
                raise ValueError(
                    f"Expected logits shape {tuple(probs_arr.shape)}, "
                    f"got {tuple(logits_arr.shape)}"
                )
        return cls(
            values=values,
            probs=probs_arr,
            confidence=confidence,
            options=opts,
            logits=logits_arr,
            extras=dict(extras or {}),
        )

    @classmethod
    def from_yes_no_probs(
        cls,
        probs: Any,
        *,
        logits: Any = None,
        extras: dict[str, Any] | None = None,
    ) -> DecisionResult:
        """Construct a ``DecisionResult`` for ``YesNo`` from ``[B]`` or ``[B, 2]`` probs."""
        arr = _to_float32_numpy(probs)
        if arr.ndim == 0:
            arr = arr.reshape(1)
        if arr.ndim == 1:
            if not np.isfinite(arr).all():
                raise ValueError("Probabilities must be finite (no NaN or inf).")
            if (arr < -1e-5).any() or (arr > 1.0 + 1e-5).any():
                raise ValueError(
                    "YesNo probabilities must lie within [0, 1] "
                    f"(got min={float(arr.min()):.4g}, max={float(arr.max()):.4g})."
                )
            p_yes = np.clip(arr, 0.0, 1.0)
            probs_arr = np.stack([p_yes, 1.0 - p_yes], axis=-1)
        elif arr.ndim == 2 and arr.shape[1] == 2:
            probs_arr = arr
        else:
            raise ValueError(
                f"Expected YesNo probs of shape [B] or [B, 2], got {tuple(arr.shape)}"
            )
        _validate_probs_2d(probs_arr)
        values = probs_arr[:, 0] >= 0.5
        confidence = probs_arr.max(axis=-1)
        logits_arr: np.ndarray | None = None
        if logits is not None:
            logits_arr = _to_float32_numpy(logits)
            if logits_arr.ndim == 0:
                logits_arr = logits_arr.reshape(1)
            if logits_arr.shape not in {probs_arr.shape, (probs_arr.shape[0],)}:
                raise ValueError(
                    f"Expected YesNo logits shape {(probs_arr.shape[0],)} or "
                    f"{tuple(probs_arr.shape)}, got {tuple(logits_arr.shape)}"
                )
        return cls(
            values=values,
            probs=probs_arr,
            confidence=confidence,
            options=("yes", "no"),
            logits=logits_arr,
            extras=dict(extras or {}),
        )

    @classmethod
    def from_score_probs(
        cls,
        probs: Any,
        scale_values: Sequence[float],
        *,
        options: Sequence[str] | None = None,
        logits: Any = None,
        extras: dict[str, Any] | None = None,
    ) -> DecisionResult:
        """Construct a ``DecisionResult`` for discrete ``Score`` (expected value)."""
        scale_arr = np.asarray(scale_values, dtype=np.float32)
        if scale_arr.ndim != 1 or scale_arr.size == 0:
            raise ValueError("scale_values must be a non-empty 1-D sequence.")
        probs_arr = _to_float32_numpy(probs)
        if probs_arr.ndim == 1:
            probs_arr = probs_arr[None, :]
        if probs_arr.ndim != 2 or probs_arr.shape[1] != len(scale_arr):
            raise ValueError(
                f"Expected score probs shape [B, {len(scale_arr)}], "
                f"got {tuple(probs_arr.shape)}"
            )
        _validate_probs_2d(probs_arr)
        opts = (
            tuple(options)
            if options is not None
            else tuple(
                str(int(v) if float(v).is_integer() else float(v)) for v in scale_values
            )
        )
        values = (probs_arr @ scale_arr).astype(np.float32)
        confidence = probs_arr.max(axis=-1)
        logits_arr: np.ndarray | None = None
        if logits is not None:
            logits_arr = _to_float32_numpy(logits)
            if logits_arr.ndim == 1:
                logits_arr = logits_arr[None, :]
            if logits_arr.shape != probs_arr.shape:
                raise ValueError(
                    f"Expected logits shape {tuple(probs_arr.shape)}, "
                    f"got {tuple(logits_arr.shape)}"
                )
        return cls(
            values=values,
            probs=probs_arr,
            confidence=confidence,
            options=opts,
            logits=logits_arr,
            extras=dict(extras or {}),
        )

    @classmethod
    def concat(cls, results: Sequence[DecisionResult]) -> DecisionResult:
        """Concatenate batch ``DecisionResult`` objects along the batch axis."""
        if not results:
            raise ValueError("Cannot concatenate an empty sequence of DecisionResult.")
        first = results[0]
        for r in results[1:]:
            if r.options != first.options:
                raise ValueError(
                    f"Cannot concatenate DecisionResult with mismatched options: "
                    f"{first.options} vs {r.options}"
                )
            for field_name in ("probs", "confidence", "logits"):
                if (getattr(r, field_name) is None) != (
                    getattr(first, field_name) is None
                ):
                    raise ValueError(
                        f"Cannot concatenate DecisionResult with inconsistent "
                        f"'{field_name}' presence."
                    )

        values = np.concatenate([r.values for r in results], axis=0)
        probs = (
            None
            if first.probs is None
            else np.concatenate([r.probs for r in results], axis=0)
        )
        confidence = (
            None
            if first.confidence is None
            else np.concatenate([r.confidence for r in results], axis=0)
        )
        logits = (
            None
            if first.logits is None
            else np.concatenate([r.logits for r in results], axis=0)
        )

        merged_extras: dict[str, Any] = {}
        all_keys = {k for r in results for k in r.extras}
        for key in all_keys:
            vals = [r.extras[key] for r in results if key in r.extras]
            if len(vals) == len(results) and all(
                isinstance(v, np.ndarray)
                and v.ndim >= 1
                and v.shape[0] == len(r.values)
                for v, r in zip(vals, results, strict=True)
            ):
                merged_extras[key] = np.concatenate(vals, axis=0)
            else:
                merged_extras[key] = vals

        return cls(
            values=values,
            probs=probs,
            confidence=confidence,
            options=first.options,
            logits=logits,
            extras=merged_extras,
        )


@dataclass(frozen=True)
class InputConstraint:
    """Declarative spatial input constraints for a model.

    Attach via ``@register(input_constraint=InputConstraint(...))`` so that
    tests and downstream tooling can inspect requirements at class level
    without instantiating the model.

    Parameters
    ----------
    min : int, optional
        Minimum spatial size (inclusive).
    max : int, optional
        Maximum spatial size (inclusive).
    divisible_by : int, optional
        Spatial size must be divisible by this value (e.g. ViT patch size).
    """

    min: int | None = None
    max: int | None = None
    divisible_by: int | None = None

    def validate(self, size: int, model_name: str = "Model") -> None:
        """Raise ``ValueError`` if *size* violates any constraint."""
        if self.min is not None and size < self.min:
            raise ValueError(
                f"{model_name} requires input size >= {self.min}, got {size}"
            )
        if self.max is not None and size > self.max:
            raise ValueError(
                f"{model_name} requires input size <= {self.max}, got {size}"
            )
        if self.divisible_by is not None and size % self.divisible_by != 0:
            raise ValueError(
                f"{model_name} requires input size divisible by "
                f"{self.divisible_by}, got {size}"
            )

    def filter_sizes(self, sizes: list[int]) -> list[int]:
        """Return the subset of *sizes* that satisfy all constraints."""
        valid = []
        for s in sizes:
            if self.min is not None and s < self.min:
                continue
            if self.max is not None and s > self.max:
                continue
            if self.divisible_by is not None and s % self.divisible_by != 0:
                continue
            valid.append(s)
        return valid

    @property
    def default_size(self) -> int:
        """A reasonable default size for input generation."""
        return self.min or 224


class DenseTokens(NamedTuple):
    """Dense output from a ViT encoder.

    Attributes
    ----------
    cls_token : torch.Tensor
        CLS token embedding, shape ``[B, D]``.
    patch_tokens : torch.Tensor
        Patch token embeddings, shape ``[B, N_patches, D]``.
    """

    cls_token: Any  # torch.Tensor [B, D]
    patch_tokens: Any  # torch.Tensor [B, N_patches, D]


class SegmentationOutput(NamedTuple):
    """Segmentation output from a segmentation model.
    Covers both semantic and instance segmentation.

    Attributes
    ----------
    probability_map : torch.Tensor
        Per-class probabilities, shape ``[B, C, H, W]`` (float).
    instance_map : torch.Tensor
        Instance ID map, shape ``[B, H, W]`` (int).
    patch_token_map : torch.Tensor
        Vision token map, shape ``[B, D, Patch_H, Patch_W]``.
        Only set when the model is a ViT.
    classes : tuple of str
        Class names in index order.

    """

    probability_map: Any = None
    instance_map: Any = None
    patch_token_map: Any = None
    classes: tuple | None = None


class SlideEncodeOutput(TypedDict):
    """Base structured output for slide encoders.

    Runtime value is a plain ``dict``. Model-specific outputs should
    subclass with ``total=False`` to declare optional extra fields, e.g.::

        class PrismSlideEncodeOutput(SlideEncodeOutput, total=False):
            latents: Any

    Attributes
    ----------
    embeddings : torch.Tensor
        Slide-level embedding, shape ``[B, D]`` or ``[D]``.
    """

    embeddings: Any  # torch.Tensor [B, D] or [D]


@runtime_checkable
class ModelBaseProtocol(Protocol):
    model: Any
    name: str

    def get_transform(self) -> Callable | None: ...

    def to(self, device) -> Self: ...

    def try_compile(self, **compile_kws: Any): ...


@runtime_checkable
class ImageModelProtocol(ModelBaseProtocol, Protocol):
    def get_transform(self) -> Callable: ...

    def encode_image(self, image, *args, **kwargs) -> ArrayLike: ...


@runtime_checkable
class ViTModelProtocol(ModelBaseProtocol, Protocol):
    grid_size: tuple[int, int]
    patch_size: tuple[int, int]

    def encode_image_dense(self, image, *args, **kwargs) -> DenseTokens: ...


@runtime_checkable
class ImageTextModelProtocol(ImageModelProtocol, Protocol):
    def encode_text(self, text, *args, **kwargs) -> ArrayLike: ...


@runtime_checkable
class SlideEncoderModelProtocol(ModelBaseProtocol, Protocol):
    def encode_slide(
        self, embeddings, coords=None, *args, **kwargs
    ) -> SlideEncodeOutput: ...


@runtime_checkable
class ZeroShotModelProtocol(ModelBaseProtocol, Protocol):
    def score(self, embeddings, prompts, *args, **kwargs) -> ArrayLike: ...


@runtime_checkable
class TextResponseModelProtocol(ModelBaseProtocol, Protocol):
    """Free-text generation conditioned on a slide representation.

    Input semantics are model-specific — read each model's ``respond``
    docstring. :class:`Prism <lazyslide_models.multimodal.Prism>` consumes the
    captioning latents produced by its ``encode_slide``, while
    :class:`Prism2 <lazyslide_models.multimodal.Prism2>` consumes raw tile
    embeddings. The protocol unifies the *capability*, not the input.
    """

    def respond(self, *args, **kwargs) -> list[str]: ...


@runtime_checkable
class SegmentationModelProtocol(ModelBaseProtocol, Protocol):
    def segment(self, image, *args, **kwargs) -> SegmentationOutput: ...


@runtime_checkable
class TilePredictionModelProtocol(ModelBaseProtocol, Protocol):
    """Named scalars per tile."""

    columns: tuple[str, ...] | None

    def predict(self, image, *args, **kwargs) -> dict[str, Any]: ...


@runtime_checkable
class DensePredictionModelProtocol(ModelBaseProtocol, Protocol):
    """One value per pixel; ``predict`` returns an activated ``[B, C, H, W]``."""

    output_mpp: float | None
    output_range: tuple[float, float] | None

    def predict(self, image, *args, **kwargs): ...


@runtime_checkable
class MarkerMapModelProtocol(DensePredictionModelProtocol, Protocol):
    """A dense map of named markers."""

    channel_names: tuple[str, ...]


@runtime_checkable
class VirtualStainModelProtocol(DensePredictionModelProtocol, Protocol):
    """A dense map of one or more RGB stains."""

    stains: tuple[str, ...]


@runtime_checkable
class FeaturePredictionModelProtocol(ModelBaseProtocol, Protocol):
    """Prediction from a precomputed tile-feature matrix.

    ``coords`` is only supplied when the model sets ``needs_coords``; per-tile
    models ignore it. See :class:`FeaturePredictionModel` for the flags that
    control how the runner feeds the model.
    """

    def predict(self, features, coords=None, *args, **kwargs) -> dict[str, Any]: ...


@runtime_checkable
class ImageGenerationModelProtocol(ModelBaseProtocol, Protocol):
    def generate(self, *args, **kwargs): ...

    def generate_conditionally(self, *args, **kwargs): ...


DecisionInputType = Literal[
    "image",
    "tile_features",
    "slide_features",
    "slide_embedding",
    "multimodal",
]


@runtime_checkable
class DecisionModelProtocol(ModelBaseProtocol, Protocol):
    """Single-pass structured decision model over runtime-defined questions."""

    input_type: ClassVar[DecisionInputType]
    supported_primitives: ClassVar[frozenset[QuestionPrimitive]]
    supports_multi_question: ClassVar[bool]

    def decide(
        self,
        inputs: Any,
        questions: Question | Sequence[Question] | Mapping[str, Question],
        *args: Any,
        **kwargs: Any,
    ) -> dict[str, DecisionResult]: ...


class ModelBase(ABC):
    model: Any

    def _repr_html_(self) -> str:
        return model_repr_html(self)

    def get_transform(self) -> Callable | None:
        return None

    def to(self, device) -> Self:
        self.model.to(device)
        return self

    def try_compile(self, **compile_kws: Any):
        try:
            self.model = torch.compile(self.model, **compile_kws)
        except Exception:  # noqa
            pass

    def estimate_param_size(self) -> int | None:
        """Count the number of parameters in a model."""
        model = self.model
        if not isinstance(model, torch.nn.Module):
            try:
                # If it's a Coco model, get the underlying PyTorch model
                model = model.model
            except (AttributeError, TypeError):
                return None
        return sum(p.numel() for p in model.parameters())

    def _resolve_method(
        self, model: torch.nn.Module, method: str
    ) -> tuple[Any, torch.nn.Module] | None:
        """Resolve method path and return (callable, target_model) for FLOPS counting."""
        if "." in method:
            parts = method.split(".")
            obj, target = model, model
            for part in parts[:-1]:
                obj = getattr(obj, part, None)
                if obj is None:
                    return None
                if isinstance(obj, torch.nn.Module):
                    target = obj
            method_obj = getattr(obj, parts[-1], None)
            return (method_obj, target) if method_obj else None

        method_obj = getattr(model, method, None) or getattr(self, method, None)
        return (method_obj, model) if method_obj else None

    def estimate_flops(
        self, *args: Any, method: str = "forward", **kwargs: Any
    ) -> int | None:
        """Count the number of flops in a model."""
        model = self.model
        if not isinstance(model, torch.nn.Module):
            try:
                model = model.model
            except (AttributeError, TypeError):
                return None
        if isinstance(model, torch.nn.DataParallel):
            model = model.module

        result = self._resolve_method(model, method)
        if result is None:
            return None

        method_obj, target = result
        is_training = model.training
        model.eval()
        with FlopCounterMode(target, display=False, depth=None) as flop_counter:
            method_obj(*args, **kwargs)
        model.train(is_training)
        return flop_counter.get_total_flops()

    @property
    def name(self) -> str:
        return self.__class__.__name__


class ImageModel(ModelBase):
    def get_transform(self) -> Callable:
        import torch
        from torchvision.transforms.v2 import (
            Compose,
            Normalize,
            Resize,
            ToDtype,
            ToImage,
        )

        return Compose(
            [
                ToImage(),
                ToDtype(dtype=torch.float32, scale=True),
                Resize(size=(224, 224), antialias=True),
                Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            ]
        )

    @abstractmethod
    def encode_image(self, image: ArrayLike, *args, **kwargs) -> ArrayLike:
        raise NotImplementedError

    def __call__(self, image: ArrayLike, *args, **kwargs):
        return self.encode_image(image)


class TimmModel(ModelBase):
    #: Upstream eval recipe, forwarded to ``get_default_transform``
    #: (``interpolation``, ``crop_pct``, ``mean``, ``std``). Registered models
    #: pin it because hub ``pretrained_cfg`` entries are often stale; ``None``
    #: (a plain timm name) reads the model's own ``pretrained_cfg``.
    transform_kws: ClassVar[dict | None] = None

    def __init__(self, name, token=None, compile=False, compile_kws=None, **kwargs):
        import timm
        from huggingface_hub import login

        if token is not None:
            login(token)

        default_kws = {"pretrained": True, "num_classes": 0}
        default_kws.update(kwargs)

        with hf_access(name):
            self.model = timm.create_model(name, **default_kws)
            try:
                self.model.eval()
            except AttributeError:
                pass

        if compile:
            self.try_compile(**(compile_kws or {}))

        if hasattr(self.model, "default_cfg"):
            self.img_size = self.model.default_cfg.get("input_size", (3, 224, 224))[1:]
        else:
            self.img_size = (224, 224)

    def get_transform(self):
        kws = self.transform_kws
        if kws is None:
            from timm.data import resolve_model_data_config

            cfg = resolve_model_data_config(self.model)
            kws = {k: cfg[k] for k in ("interpolation", "crop_pct", "mean", "std")}
        return get_default_transform(self.img_size, **kws)

    @torch.inference_mode()
    def encode_image(self, image: torch.Tensor, *args, **kwargs) -> ArrayLike:
        return self.model(image)


class TimmViTModel(TimmModel):
    def __init__(self, name, token=None, compile=False, compile_kws=None, **kwargs):
        super().__init__(
            name, token=token, compile=compile, compile_kws=compile_kws, **kwargs
        )
        from timm.models import VisionTransformer

        self.is_timm_vit = isinstance(self.model, VisionTransformer)
        if not self.is_timm_vit:
            raise ValueError(f"Model {name} is not a timm VisionTransformer")

        patch_embed = self.model.patch_embed
        self.img_size: tuple[int, int] = patch_embed.img_size
        self.patch_size: tuple[int, int] = patch_embed.patch_size
        self.grid_size: tuple[int, int] = patch_embed.grid_size
        self.num_prefix_tokens: int = int(self.model.num_prefix_tokens)

    @torch.inference_mode()
    def encode_image_dense(self, image: torch.Tensor, *args, **kwargs) -> DenseTokens:
        out = self.model.forward_features(image)
        return DenseTokens(
            cls_token=out[:, 0],
            patch_tokens=out[:, self.num_prefix_tokens :],
        )


class SlideEncoderModel(ModelBase):
    """Base class for slide-level encoders.

    ``encode_slide`` must return a :class:`SlideEncodeOutput` (a ``TypedDict``)
    with at least an ``"embeddings"`` key containing the primary slide
    embedding tensor. Models may declare a subclass with ``total=False`` to
    add extra fields (e.g. ``"latents"`` for captioning-ready
    representations).
    """

    @abstractmethod
    def encode_slide(self, embeddings, coords=None, **kwargs) -> SlideEncodeOutput:
        raise NotImplementedError


class ImageTextModel(ImageModel):
    @abstractmethod
    def encode_text(self, text, *args, **kwargs) -> ArrayLike:
        raise NotImplementedError

    def tokenize(self, text, *args, **kwargs):
        raise NotImplementedError


class SegmentationModel(ModelBase):
    def get_transform(self):
        import torch
        from torchvision.transforms.v2 import Compose, Normalize, ToDtype, ToImage

        return Compose(
            [
                ToImage(),
                ToDtype(dtype=torch.float32, scale=True),
                Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            ]
        )

    @abstractmethod
    def segment(self, image) -> SegmentationOutput:
        raise NotImplementedError


class TilePredictionModel(ModelBase):
    """Base class for models returning named scalars per tile.

    Attributes
    ----------
    columns : tuple of str, optional
        Output column names, in the order ``predict`` returns them. ``None``
        when the columns are only known after loading weights, for example
        :class:`DeepSpotM <lazyslide_models.tile_prediction.DeepSpotM>`, whose
        gene panel depends on its constructor arguments.
    """

    columns: tuple[str, ...] | None = None

    @abstractmethod
    def predict(self, image) -> dict[str, Any]:
        """Predict from a ``[B, C, H, W]`` tile batch.

        Returns a dict of NumPy arrays, one length-``B`` column per entry, so a
        model can return several named outputs at once. As with
        :class:`DensePredictionModel`, the values are final and
        post-activation: a caller never applies one.
        """
        raise NotImplementedError


class DensePredictionModel(ModelBase):
    """Base class for models returning one value per pixel.

    ``predict`` should return the model's **final, post-activation** output. Whatever
    activation the model was trained with is applied inside ``predict``, so a
    caller never applies one.

    Attributes
    ----------
    output_mpp : float, optional
        Resolution of the output. ``None`` means the output lands on the input
        tile's own grid, which is the common case; set it when the model
        predicts onto a coarser or finer grid than it was given.
    output_range : tuple of float, optional
        ``(low, high)`` bounds the post-activation values fall within, so a
        runner can pick a storage dtype instead of defaulting to float32.
        ``None`` means unbounded, which is also what a model with a linear
        output head should declare.
    """

    output_mpp: float | None = None
    output_range: tuple[float, float] | None = None

    @abstractmethod
    def predict(self, image):
        """Predict from a ``[B, C, H, W]`` tile batch.

        Returns a float tensor of shape ``[B, C, H, W]``, already activated and
        within :attr:`output_range` when that is declared.
        """
        raise NotImplementedError


class MarkerMapModel(DensePredictionModel, ABC):
    """A dense map of named markers, one channel each.

    ``predict`` returns ``[B, C, H, W]`` with ``C == len(channel_names)``.

    Attributes
    ----------
    channel_names : tuple of str
        Marker names, in channel order.
    """

    channel_names: tuple[str, ...]


class VirtualStainModel(DensePredictionModel, ABC):
    """A dense map of one or more synthesised RGB stains.

    ``predict`` returns ``[B, C, H, W]`` with ``C == 3 * len(stains)``, ordered
    RGB-major: channels ``3i`` to ``3i + 2`` are the RGB planes of
    ``stains[i]``. Staying 4-D rather than ``[B, N, 3, H, W]`` keeps one tensor
    contract across both dense classes, so a runner needs only one stitching
    implementation and splits the result afterwards.

    Attributes
    ----------
    stains : tuple of str
        The stains synthesised, e.g. ``("PAS",)`` or ``("HER2 IHC",)``. There is
        no default: a virtual stain that does not say which stain it produces
        carries no usable metadata, since its channels are only ``R``, ``G``,
        ``B``.
    """

    stains: tuple[str, ...]


class FeaturePredictionModel(ModelBase):
    """Base class for models that predict from a tile-feature matrix.

    Two class-level flags tell the runner how to feed the model. The defaults
    describe a per-tile model, which the runner may batch freely:

    Attributes
    ----------
    features_model_name : str, optional
        Registry key of the vision model whose features this model consumes.
        Used to resolve the input feature table when the caller does not name
        one.
    needs_coords : bool, default: False
        Whether ``predict`` requires tile coordinates. When set, the runner
        passes an ``[n_tiles, 2]`` array of tile origins as ``coords``.
    whole_slide : bool, default: False
        Whether the model must see every tile in a single call. Set this for
        models with spatial context — batching them would silently produce
        wrong predictions, since each batch would only see part of the slide.
    """

    features_model_name: str | None = None
    needs_coords: bool = False
    whole_slide: bool = False

    @abstractmethod
    def predict(self, features, coords=None) -> dict[str, Any]:
        raise NotImplementedError


class ImageGenerationModel(ModelBase):
    def generate(self, *args, **kwargs):
        raise NotImplementedError

    def generate_conditionally(self, *args, **kwargs):
        raise NotImplementedError


class DecisionModel(ModelBase):
    """Base class for single-pass structured decision models.

    Decision models take an input batch (e.g. H&E tiles) and one or more typed
    :class:`Question` instances (:class:`Choice`, :class:`YesNo`, :class:`Score`),
    returning calibrated probabilities and structured decisions in a single
    forward pass.

    Attributes
    ----------
    input_type : str, default: "image"
        Kind of input consumed by :meth:`decide` (``"image"``,
        ``"tile_features"``, ``"slide_features"``, ``"slide_embedding"``, or
        ``"multimodal"``).
    supported_primitives : frozenset of QuestionPrimitive
        Question primitives accepted by :meth:`decide`. Subclasses that score
        candidate sets can use :meth:`lower_to_choice` and
        :meth:`unpack_choice_probs` to support all three standard primitives.
    supports_multi_question : bool, default: True
        Whether the model natively evaluates multiple questions in a single
        input prefill pass.
    """

    model: Any = None
    input_type: ClassVar[DecisionInputType] = "image"
    supported_primitives: ClassVar[frozenset[QuestionPrimitive]] = frozenset(
        {
            QuestionPrimitive.choice,
            QuestionPrimitive.yes_no,
            QuestionPrimitive.score,
        }
    )
    supports_multi_question: ClassVar[bool] = True

    def to(self, device) -> Self:
        if isinstance(getattr(self, "model", None), torch.nn.Module):
            self.model.to(device)
        return self

    def try_compile(self, **compile_kws: Any):
        if isinstance(getattr(self, "model", None), torch.nn.Module):
            super().try_compile(**compile_kws)

    def validate_questions(
        self,
        questions: Question | Sequence[Question] | Mapping[str, Question],
    ) -> dict[str, Question]:
        """Normalize ``questions`` into ``{name: Question}`` and validate primitives."""
        if isinstance(questions, Question):
            named = {questions.name or "q0": questions}
        elif isinstance(questions, Mapping):
            if not questions:
                raise ValueError("questions mapping must not be empty.")
            named = {}
            for key, q in questions.items():
                if not isinstance(key, str) or not key.strip():
                    raise ValueError(
                        f"Question key must be a non-empty str, got {key!r}"
                    )
                if not isinstance(q, Question):
                    raise TypeError(
                        f"Expected Question for key {key!r}, got {type(q).__name__}"
                    )
                if q.name is not None and q.name != key:
                    raise ValueError(
                        f"Conflicting question name: mapping key is {key!r}, "
                        f"but Question.name is {q.name!r}."
                    )
                named[key] = q
        elif isinstance(questions, Sequence) and not isinstance(
            questions, (str, bytes)
        ):
            if not questions:
                raise ValueError("questions sequence must not be empty.")
            named = {}
            for i, q in enumerate(questions):
                if not isinstance(q, Question):
                    raise TypeError(
                        f"Expected Question at index {i}, got {type(q).__name__}"
                    )
                key = q.name or f"q{i}"
                if key in named:
                    raise ValueError(f"Duplicate question name {key!r}.")
                named[key] = q
        else:
            raise TypeError(
                "questions must be a Question, a sequence of Questions, "
                f"or a mapping of name -> Question, got {type(questions).__name__}"
            )

        for name, q in named.items():
            if q.primitive not in self.supported_primitives:
                supported = ", ".join(
                    sorted(p.value for p in self.supported_primitives)
                )
                raise NotImplementedError(
                    f"{self.name} does not support '{q.primitive.value}' questions "
                    f"(question {name!r}). Supported: {supported}"
                )

        return named

    @staticmethod
    def lower_to_choice(question: Question) -> Choice:
        """Lower ``YesNo`` or discrete ``Score`` into a ``Choice`` over candidates.

        Choice-native models (such as PathJev-P) can call this to score all
        three standard primitives through a single candidate-scoring head, then
        reconstruct the typed output with :meth:`unpack_choice_probs`.
        """
        if isinstance(question, Choice):
            return question
        if isinstance(question, YesNo):
            return Choice(
                question.prompt,
                {"yes": "Yes", "no": "No"},
                name=question.name,
            )
        if isinstance(question, Score):
            return Choice(
                question.prompt,
                {
                    opt_id: desc
                    for opt_id, (_, desc) in zip(
                        question.option_ids, question.scale, strict=True
                    )
                },
                name=question.name,
            )
        raise NotImplementedError(
            f"Cannot lower question of type {type(question).__name__} to Choice."
        )

    @staticmethod
    def unpack_choice_probs(
        question: Question,
        probs: Any,
        options: Sequence[str],
        *,
        logits: Any = None,
        extras: dict[str, Any] | None = None,
    ) -> DecisionResult:
        """Pack candidate probabilities back into the typed ``DecisionResult``."""
        if isinstance(question, Choice):
            return DecisionResult.from_choice_probs(
                probs, options, logits=logits, extras=extras
            )
        if isinstance(question, YesNo):
            opts = tuple(options)
            if len(opts) != 2 or set(opts) != {"yes", "no"}:
                raise ValueError(
                    f"YesNo unpack expects options containing 'yes' and 'no', got {opts!r}"
                )
            probs_arr = _to_float32_numpy(probs)
            if probs_arr.ndim == 1:
                probs_arr = probs_arr[None, :]
            if probs_arr.ndim != 2 or probs_arr.shape[1] != 2:
                raise ValueError(
                    f"Expected YesNo choice probs shape [B, 2], got {tuple(probs_arr.shape)}"
                )
            order = [opts.index("yes"), opts.index("no")]
            probs_arr = probs_arr[:, order]
            logits_arr = None
            if logits is not None:
                logits_arr = _to_float32_numpy(logits)
                if logits_arr.ndim == 1:
                    logits_arr = logits_arr[None, :]
                if logits_arr.ndim == 2 and logits_arr.shape[1] == 2:
                    logits_arr = logits_arr[:, order]
            return DecisionResult.from_yes_no_probs(
                probs_arr, logits=logits_arr, extras=extras
            )
        if isinstance(question, Score):
            opts = tuple(options)
            expected_ids = question.option_ids
            if len(opts) != len(expected_ids) or set(opts) != set(expected_ids):
                raise ValueError(
                    f"Score unpack expects options matching {expected_ids!r}, "
                    f"got {opts!r}"
                )
            probs_arr = _to_float32_numpy(probs)
            if probs_arr.ndim == 1:
                probs_arr = probs_arr[None, :]
            if probs_arr.ndim != 2 or probs_arr.shape[1] != len(expected_ids):
                raise ValueError(
                    f"Expected Score choice probs shape [B, {len(expected_ids)}], "
                    f"got {tuple(probs_arr.shape)}"
                )
            order = [opts.index(oid) for oid in expected_ids]
            probs_arr = probs_arr[:, order]
            logits_arr = None
            if logits is not None:
                logits_arr = _to_float32_numpy(logits)
                if logits_arr.ndim == 1:
                    logits_arr = logits_arr[None, :]
                if logits_arr.ndim == 2 and logits_arr.shape[1] == len(expected_ids):
                    logits_arr = logits_arr[:, order]
            return DecisionResult.from_score_probs(
                probs_arr,
                question.scale_values,
                options=expected_ids,
                logits=logits_arr,
                extras=extras,
            )
        raise NotImplementedError(
            f"Cannot unpack probabilities for question type {type(question).__name__}."
        )

    @abstractmethod
    def decide(
        self,
        inputs: Any,
        questions: Question | Sequence[Question] | Mapping[str, Question],
        **kwargs: Any,
    ) -> dict[str, DecisionResult]:
        """Score one or more typed questions on a batch of inputs."""
        raise NotImplementedError
