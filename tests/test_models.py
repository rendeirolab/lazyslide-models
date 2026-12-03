"""
Unified model test suite — protocol / method-based dispatch.

Tests are parametrised by **which methods a model class exposes** (via
``hasattr`` on the class), not by ``ModelTask``.  Adding a new model to the
registry automatically includes it in every test whose required method it
implements — no changes to this file required.

Each image-consuming method also has a ``_sizes`` variant that feeds the
model images at 224, 256, 448 and 512 to verify the transform handles
non-native spatial sizes correctly. On ``--device cpu``, ``test_segment_sizes``
skips Cellpose-SAM sizes above 256 (448/512 is a GPU job). Other segmenters
still run every size on CPU.

Device is configured via ``--device`` CLI flag (default: cpu).
Gated models carry the ``gated`` mark so they can be filtered with
``-m 'not gated'``.

Usage examples
--------------
pytest tests/test_models.py                              # CPU, all non-gated
pytest tests/test_models.py -m 'not gated'               # explicit filter
pytest tests/test_models.py --device=cuda                # GPU
pytest tests/test_models.py --device=mps                 # Apple Silicon
pytest tests/test_models.py -k uni                       # single model
pytest tests/test_models.py --skip-models=histoplus,sam  # manual exclusions
pytest tests/test_models.py -k encode_image              # one capability
pytest tests/test_models.py -k "sizes and 512"           # multi-size at 512
"""

from __future__ import annotations

import math
import re
from pathlib import Path

import pytest
import torch
from conftest import all_models, models_with_method, models_with_method_x_size
from contracts import VALIDATOR, check_prediction
from inputs import INPUT_FACTORY

from lazyslide_models import MODEL_REGISTRY
from lazyslide_models.base import DenseTokens, ModelTask

# ── Load references.bib keys once at import time ─────────────────────────────

BIB_FILE = Path(__file__).resolve().parent.parent / "references.bib"
BIB_KEYS: frozenset[str] = frozenset()
if BIB_FILE.exists():
    BIB_KEYS = frozenset(
        re.findall(r"@\w+\{([^,]+),", BIB_FILE.read_text(encoding="utf-8"))
    )

# Slide encoders that only run on CUDA with `flash-attn` installed.
CUDA_ONLY_SLIDE_ENCODERS = frozenset(
    {"gigapath-slide-encoder", "gigapath-flash-slide-encoder"}
)

# Cellpose-SAM at 448/512 is ~25 min on cpu-upgrade. CPU CI covers <=256
# for that model only; weekly t4-small runs 448/512 via --device cuda.
CPU_MAX_CELLPOSE_SEGMENT_SIZE = 256
GENERATE_SMOKE_STEPS_CPU = 2
GENERATE_SMOKE_STEPS_CUDA = 20

# ── Shared image-prep helper ────────────────────────────────────────────────


def _prepare_image(model, image, device: str = "cpu"):
    """Apply model transform if present; otherwise return the raw image.

    Models with ``get_transform() is None`` handle preprocessing internally
    (e.g. via their own HuggingFace processor).  Passing a pre-converted
    tensor to those models would bypass their processor and cause errors.
    """
    transform = model.get_transform()
    if transform is None:
        # Return raw numpy image — the model's encode_image handles preprocessing
        return image
    t = transform(image)
    # Some transforms already return a batched tensor; add batch dim if not
    if isinstance(t, torch.Tensor) and t.ndim == 3:
        t = t.unsqueeze(0)
    if isinstance(t, torch.Tensor):
        t = t.to(device)
    return t


# ═══════════════════════════════════════════════════════════════════════════════
# Model attributes — every registered model must expose core metadata
# ═══════════════════════════════════════════════════════════════════════════════


@pytest.mark.parametrize("model_name", all_models())
def test_model_attributes(model_name: str) -> None:
    """Every model must have name, task, license, commercial set.

    Reads class attributes only — no weights are loaded, which is why this
    test keeps running for the whole registry even on a selective run.
    """
    cls = MODEL_REGISTRY[model_name]

    assert cls.name is not None, "model.name is None"

    task = getattr(cls, "task", None)
    assert task is not None, "cls.task is None"
    assert isinstance(task, (ModelTask, list)), (
        f"task should be ModelTask or list, got {type(task)}"
    )
    if cls.task != ModelTask.cv_feature:
        assert getattr(cls, "license", None) is not None, "cls.license is None"
        assert getattr(cls, "commercial", None) is not None, "cls.commercial is None"

    bib_key = getattr(cls, "bib_key", None)
    if bib_key is not None and BIB_KEYS:
        assert bib_key in BIB_KEYS, f"bib_key '{bib_key}' not found in references.bib"


@pytest.mark.parametrize("model_name", all_models())
def test_model_eval_mode(model_name: str, load_model) -> None:
    """Weights must load in inference mode, with dropout and DropPath off.

    Exported ``.pt2`` graphs are skipped: their mode is baked in at export
    time, and the flag on the loaded ``GraphModule`` does not reflect it.
    """
    from torch.fx import GraphModule

    net = getattr(load_model(model_name), "model", None)
    if not isinstance(net, torch.nn.Module) or isinstance(net, GraphModule):
        pytest.skip("no eager torch module to check")
    assert not net.training, f"{model_name} is in training mode after loading"


# ═══════════════════════════════════════════════════════════════════════════════
# encode_image — models with encode_image method
# ═══════════════════════════════════════════════════════════════════════════════


@pytest.mark.parametrize("model_name", models_with_method("encode_image"))
def test_encode_image(model_name: str, load_model, device: str) -> None:
    """encode_image() must return a 2-D float Tensor (B, D)."""
    model = load_model(model_name)
    inp = INPUT_FACTORY[ModelTask.vision](model)
    img = _prepare_image(model, inp.image, device)
    out = model.encode_image(img)
    VALIDATOR[ModelTask.vision](out)


@pytest.mark.parametrize(
    "model_name, image_size", models_with_method_x_size("encode_image")
)
def test_encode_image_sizes(
    model_name: str, image_size: int, load_model, device: str
) -> None:
    """encode_image() must return (B, D) float Tensor for various input sizes."""
    model = load_model(model_name)
    inp = INPUT_FACTORY[ModelTask.vision](model, size=image_size)
    img = _prepare_image(model, inp.image, device)
    out = model.encode_image(img)
    VALIDATOR[ModelTask.vision](out)


# ═══════════════════════════════════════════════════════════════════════════════
# encode_image_dense — ViT models that expose patch-level features
# ═══════════════════════════════════════════════════════════════════════════════


@pytest.mark.parametrize("model_name", models_with_method("encode_image_dense"))
def test_encode_image_dense(model_name: str, load_model, device: str) -> None:
    """encode_image_dense() must return a DenseTokens(cls_token, patch_tokens)."""
    model = load_model(model_name)
    inp = INPUT_FACTORY[ModelTask.vision](model)
    img = _prepare_image(model, inp.image, device)
    out = model.encode_image_dense(img)

    _assert_dense_tokens(out)


@pytest.mark.parametrize(
    "model_name, image_size", models_with_method_x_size("encode_image_dense")
)
def test_encode_image_dense_sizes(
    model_name: str, image_size: int, load_model, device: str
) -> None:
    """encode_image_dense() must return DenseTokens for various input sizes."""
    model = load_model(model_name)
    inp = INPUT_FACTORY[ModelTask.vision](model, size=image_size)
    img = _prepare_image(model, inp.image, device)
    out = model.encode_image_dense(img)

    _assert_dense_tokens(out)


def _assert_dense_tokens(out) -> None:
    """Shared assertions for DenseTokens output."""
    assert isinstance(out, DenseTokens), (
        f"encode_image_dense must return DenseTokens, got {type(out).__name__}"
    )

    assert isinstance(out.cls_token, torch.Tensor), "cls_token must be a Tensor"
    assert out.cls_token.ndim == 2, (
        f"cls_token should be (B, D), got shape {tuple(out.cls_token.shape)}"
    )
    assert out.cls_token.is_floating_point(), (
        f"cls_token expected float dtype, got {out.cls_token.dtype}"
    )

    assert isinstance(out.patch_tokens, torch.Tensor), "patch_tokens must be a Tensor"
    assert out.patch_tokens.ndim == 3, (
        f"patch_tokens should be (B, N, D), got shape {tuple(out.patch_tokens.shape)}"
    )
    assert out.patch_tokens.is_floating_point(), (
        f"patch_tokens expected float dtype, got {out.patch_tokens.dtype}"
    )

    assert out.cls_token.shape[-1] == out.patch_tokens.shape[-1], (
        f"embedding dim mismatch: cls_token {out.cls_token.shape[-1]} "
        f"vs patch_tokens {out.patch_tokens.shape[-1]}"
    )

    # Inputs are square, so the patch grid is too
    n = out.patch_tokens.shape[1]
    assert math.isqrt(n) ** 2 == n, (
        f"{n} patch tokens do not form a square grid: prefix or register "
        f"tokens leaked into patch_tokens"
    )


# ═══════════════════════════════════════════════════════════════════════════════
# encode_text — models with encode_text method
# ═══════════════════════════════════════════════════════════════════════════════


@pytest.mark.parametrize("model_name", models_with_method("encode_text"))
def test_encode_text(model_name: str, load_model, device: str) -> None:
    """encode_image + encode_text must return matching (B, D) float Tensors."""
    model = load_model(model_name)
    inp = INPUT_FACTORY[ModelTask.multimodal](model)
    img = _prepare_image(model, inp.image, device)
    img_emb = model.encode_image(img)
    txt_emb = model.encode_text(inp.texts)
    VALIDATOR[ModelTask.multimodal](img_emb, txt_emb)


@pytest.mark.parametrize(
    "model_name, image_size", models_with_method_x_size("encode_text")
)
def test_encode_text_sizes(
    model_name: str, image_size: int, load_model, device: str
) -> None:
    """encode_image + encode_text must match (B, D) for various input sizes."""
    model = load_model(model_name)
    inp = INPUT_FACTORY[ModelTask.multimodal](model, size=image_size)
    img = _prepare_image(model, inp.image, device)
    img_emb = model.encode_image(img)
    txt_emb = model.encode_text(inp.texts)
    VALIDATOR[ModelTask.multimodal](img_emb, txt_emb)


# ═══════════════════════════════════════════════════════════════════════════════
# segment — models with segment method
# ═══════════════════════════════════════════════════════════════════════════════


def _prepare_segment_image(model, image, device: str = "cpu"):
    """Prepare image for segmentation models."""
    transform = model.get_transform()
    if transform is not None:
        img = transform(image)
        if img.ndim == 3:
            img = img.unsqueeze(0)
    else:
        img = torch.from_numpy(image).unsqueeze(0)  # keep uint8 for models that want it
    if isinstance(img, torch.Tensor):
        img = img.to(device)
    return img


@pytest.mark.parametrize("model_name", models_with_method("segment"))
def test_segment(model_name: str, load_model, device: str) -> None:
    """segment() must return a SegmentationOutput with valid fields."""
    model = load_model(model_name)
    inp = INPUT_FACTORY[ModelTask.segmentation](model)
    img = _prepare_segment_image(model, inp.image, device)
    out = model.segment(img)
    VALIDATOR[ModelTask.segmentation](out)
    _assert_maps_cover_input(out, inp.image)


@pytest.mark.parametrize("model_name, image_size", models_with_method_x_size("segment"))
def test_segment_sizes(
    model_name: str, image_size: int, load_model, device: str
) -> None:
    """segment() must return a dict with canonical keys for various input sizes."""
    if (
        model_name == "cellpose"
        and device == "cpu"
        and image_size > CPU_MAX_CELLPOSE_SEGMENT_SIZE
    ):
        pytest.skip(
            f"cellpose segment at {image_size} is CUDA-only; CPU CI covers "
            f"<={CPU_MAX_CELLPOSE_SEGMENT_SIZE}"
        )
    model = load_model(model_name)
    inp = INPUT_FACTORY[ModelTask.segmentation](model, size=image_size)
    img = _prepare_segment_image(model, inp.image, device)
    out = model.segment(img)
    VALIDATOR[ModelTask.segmentation](out)
    _assert_maps_cover_input(out, inp.image)


def _assert_maps_cover_input(out, image) -> None:
    """Maps are stitched back into the slide tile by tile, so they must be
    in the input's pixel frame, not the network's resized one."""
    for name in ("probability_map", "instance_map"):
        m = getattr(out, name)
        if m is not None:
            assert tuple(m.shape[-2:]) == image.shape[:2], (
                f"segment().{name} is {tuple(m.shape[-2:])}, "
                f"input tile is {image.shape[:2]}"
            )


# ═══════════════════════════════════════════════════════════════════════════════
# encode_slide — models with encode_slide method
# ═══════════════════════════════════════════════════════════════════════════════


@pytest.mark.parametrize("model_name", models_with_method("encode_slide"))
def test_encode_slide(model_name: str, load_model, device: str) -> None:
    """encode_slide() must return a dict with 'embeddings' key (float Tensor, 1-D or 2-D)."""
    # The GigaPath LongNet slide encoders rely on flash-attn (CUDA-only) —
    # upstream DilatedAttention has no CPU/MPS fallback. Skip outside CUDA.
    if model_name in CUDA_ONLY_SLIDE_ENCODERS and device != "cuda":
        pytest.skip(
            f"{model_name} requires CUDA + flash-attn (no CPU/MPS support upstream)"
        )
    model = load_model(model_name)
    inp = INPUT_FACTORY[ModelTask.slide_encoder](model)
    # Add batch dim: (1, N, D) embeddings and (1, N, 2) coords
    out = model.encode_slide(
        inp.embeddings.unsqueeze(0).to(device),
        coords=inp.coords.unsqueeze(0).to(device),
        base_tile_size=256,
    )
    VALIDATOR[ModelTask.slide_encoder](out)


# ═══════════════════════════════════════════════════════════════════════════════
# predict — tile prediction / cv_feature (NOT style transfer)
# ═══════════════════════════════════════════════════════════════════════════════


def _predict_models() -> list[pytest.param]:
    """Every model with ``predict()``.

    ``style_transfer`` and ``tile_prediction`` used to be split here by whether
    the class defined ``get_channel_names``. The model's class now carries its
    output contract, so there is nothing left to split on. One test covers
    them all and the validator dispatches on the class.
    """
    params = []
    for p in models_with_method("predict"):
        name = p.values[0]
        cls = MODEL_REGISTRY[name]
        marks = [pytest.mark.gated] if getattr(cls, "is_gated", False) else []
        params.append(pytest.param(name, marks=marks, id=name))
    return sorted(params, key=lambda p: p.values[0])


def _predict_models_x_size() -> list[pytest.param]:
    """_predict_models() × per-model sizes (respects input_constraint)."""
    from conftest import _sizes_for_model

    params = []
    for mp in _predict_models():
        name = mp.values[0]
        marks = list(mp.marks)
        cls = MODEL_REGISTRY[name]
        tasks = cls.task if isinstance(cls.task, list) else [cls.task]
        if ModelTask.feature_prediction in tasks:
            continue
        for size in _sizes_for_model(cls):
            params.append(pytest.param(name, size, marks=marks, id=f"{name}-{size}"))
    return params


def _prepare_predict_input(model, value, device: str = "cpu"):
    """Prepare image or feature input for prediction models."""
    transform = model.get_transform()
    if transform is not None:
        value = transform(value)
        if isinstance(value, torch.Tensor) and value.ndim == 3:
            value = value.unsqueeze(0)
    if isinstance(value, torch.Tensor):
        value = value.to(device)
    return value


def _validate_predict(model, task, out) -> None:
    """Feature-prediction models keep the task-based validator; the rest are
    dispatched on their model class."""
    if task is ModelTask.feature_prediction:
        VALIDATOR[task](out)
    else:
        check_prediction(model, out)


@pytest.mark.parametrize("model_name", _predict_models())
def test_predict(model_name: str, load_model, device: str) -> None:
    """predict() must return the output type its model class promises."""
    model = load_model(model_name)
    # Resolve task for input lookup
    raw_task = MODEL_REGISTRY[model_name].task
    task = raw_task[0] if isinstance(raw_task, list) else raw_task
    inp = INPUT_FACTORY[task](model)
    value = _prepare_predict_input(model, inp[0], device)
    coords = getattr(inp, "coords", None)
    with torch.inference_mode():
        out = model.predict(value) if coords is None else model.predict(value, coords)
    _validate_predict(model, task, out)


@pytest.mark.parametrize("model_name, image_size", _predict_models_x_size())
def test_predict_sizes(
    model_name: str, image_size: int, load_model, device: str
) -> None:
    """predict() must hold its output contract across input sizes."""
    model = load_model(model_name)
    raw_task = MODEL_REGISTRY[model_name].task
    task = raw_task[0] if isinstance(raw_task, list) else raw_task
    inp = INPUT_FACTORY[task](model, size=image_size)
    value = _prepare_predict_input(model, inp[0], device)
    coords = getattr(inp, "coords", None)
    with torch.inference_mode():
        out = model.predict(value) if coords is None else model.predict(value, coords)
    _validate_predict(model, task, out)


# ═══════════════════════════════════════════════════════════════════════════════
# image generation — generate method
# ═══════════════════════════════════════════════════════════════════════════════


@pytest.mark.parametrize("model_name", models_with_method("generate"))
def test_image_generation(model_name: str, load_model, device: str) -> None:
    """generate() must return non-None.

    Smoke test (diffusers CI practice): 2 steps on CPU, 20 on CUDA.
    Production defaults like CytoSyn's 250 steps are not a unit-test contract.
    """
    steps = GENERATE_SMOKE_STEPS_CPU if device == "cpu" else GENERATE_SMOKE_STEPS_CUDA
    model = load_model(model_name)
    with torch.inference_mode():
        out = model.generate(num_inference_steps=steps)
    VALIDATOR[ModelTask.image_generation](out)


# ═══════════════════════════════════════════════════════════════════════════════
# decide — decision models
# ═══════════════════════════════════════════════════════════════════════════════


@pytest.mark.parametrize("model_name", models_with_method("decide"))
def test_decide(model_name: str, load_model, device: str) -> None:
    """decide() must return dict[str, DecisionResult] matching the contract."""
    model = load_model(model_name)
    inp = INPUT_FACTORY[ModelTask.decision](model)
    img = _prepare_image(model, inp.image, device)
    out = model.decide(img, inp.questions)
    assert set(out) == set(inp.questions)
    VALIDATOR[ModelTask.decision](out, questions=inp.questions)


@pytest.mark.parametrize(
    "model_name, image_size",
    [
        p
        for p in models_with_method_x_size("decide")
        if getattr(MODEL_REGISTRY[p.values[0]], "input_type", "image") == "image"
    ],
)
def test_decide_sizes(
    model_name: str, image_size: int, load_model, device: str
) -> None:
    """decide() must handle non-native spatial sizes via its transform."""
    model = load_model(model_name)
    inp = INPUT_FACTORY[ModelTask.decision](model, size=image_size)
    img = _prepare_image(model, inp.image, device)
    out = model.decide(img, inp.questions)
    assert set(out) == set(inp.questions)
    VALIDATOR[ModelTask.decision](out, questions=inp.questions)
