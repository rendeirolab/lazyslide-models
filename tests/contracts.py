"""
Output contract validators for each model task.

Pure functions — no model names, no if/else.
Each function raises ``AssertionError`` with a descriptive message when the
contract is violated.

The ``VALIDATOR`` dispatch table maps ``ModelTask`` → validator function.
Extend only this table when a new task is added.

Note: ``check_multimodal`` takes two arguments (img_emb, txt_emb).
All other validators take a single ``output`` argument.
"""

from __future__ import annotations

import numpy as np
import torch

from lazyslide_models.base import (
    Choice,
    DecisionResult,
    DensePredictionModel,
    ModelTask,
    Score,
    SegmentationOutput,
    YesNo,
)

# ── Shared helpers ────────────────────────────────────────────────────────────


def _tensor(out, tag: str) -> torch.Tensor:
    assert isinstance(out, torch.Tensor), (
        f"{tag}: expected torch.Tensor, got {type(out).__name__}"
    )
    return out


def _2d_float(t: torch.Tensor, tag: str) -> None:
    assert t.ndim == 2, f"{tag}: expected 2-D tensor, got shape {tuple(t.shape)}"
    assert t.is_floating_point(), f"{tag}: expected float dtype, got {t.dtype}"


def _dict(out, tag: str) -> dict:
    assert isinstance(out, dict), f"{tag}: expected dict, got {type(out).__name__}"
    return out


# ── Per-task validators ───────────────────────────────────────────────────────


def check_vision(output) -> None:
    """encode_image → Tensor (B, D), float."""
    _2d_float(_tensor(output, "encode_image"), "encode_image")


def check_multimodal(img_emb, txt_emb) -> None:
    """encode_image + encode_text → both Tensor (B, D) float with same D."""
    _2d_float(_tensor(img_emb, "image_embedding"), "image_embedding")
    _2d_float(_tensor(txt_emb, "text_embedding"), "text_embedding")
    assert img_emb.shape[1] == txt_emb.shape[1], (
        f"Embedding dim mismatch: image={img_emb.shape[1]}, text={txt_emb.shape[1]}"
    )


def check_segmentation(output) -> None:
    """segment → SegmentationOutput NamedTuple."""
    assert isinstance(output, SegmentationOutput), (
        f"segment(): expected SegmentationOutput, got {type(output).__name__}"
    )

    prob = output.probability_map
    inst = output.instance_map
    token = output.patch_token_map
    classes = output.classes

    assert prob is not None or inst is not None, (
        "segment(): at least probability_map or instance_map must be set"
    )

    if prob is not None:
        assert isinstance(prob, (torch.Tensor, np.ndarray)), (
            f"segment().probability_map: expected Tensor or ndarray, got {type(prob).__name__}"
        )
        p = torch.as_tensor(prob)
        assert p.ndim == 4, (
            f"segment().probability_map: expected 4-D [B, C, H, W], got shape {tuple(p.shape)}"
        )
        assert p.is_floating_point(), (
            f"segment().probability_map: expected float dtype, got {p.dtype}"
        )

    if inst is not None:
        assert isinstance(inst, (torch.Tensor, np.ndarray)), (
            f"segment().instance_map: expected Tensor or ndarray, got {type(inst).__name__}"
        )
        i = torch.as_tensor(inst)
        assert i.ndim == 3, (
            f"segment().instance_map: expected 3-D [B, H, W], got shape {tuple(i.shape)}"
        )

    if token is not None:
        assert isinstance(token, (torch.Tensor, np.ndarray)), (
            f"segment().patch_token_map: expected Tensor or ndarray, got {type(token).__name__}"
        )
        t = torch.as_tensor(token)
        assert t.ndim == 4, (
            f"segment().patch_token_map: expected 4-D [B, D, H, W], got shape {tuple(t.shape)}"
        )
        assert t.is_floating_point(), (
            f"segment().patch_token_map: expected float dtype, got {t.dtype}"
        )

    if classes is not None:
        assert isinstance(classes, tuple), (
            f"segment().classes: expected tuple, got {type(classes).__name__}"
        )
        assert all(isinstance(c, str) for c in classes), (
            "segment().classes: all entries must be str"
        )
        if prob is not None:
            n_channels = torch.as_tensor(prob).shape[1]
            assert len(classes) == n_channels, (
                f"segment().classes length ({len(classes)}) != "
                f"probability_map channels ({n_channels})"
            )


def check_slide_encoder(output) -> None:
    """encode_slide → dict with at least 'embeddings' key containing a float Tensor."""
    d = _dict(output, "encode_slide()")
    assert "embeddings" in d, (
        f"encode_slide() must return a dict with 'embeddings' key, got keys: {set(d.keys())}"
    )
    t = _tensor(d["embeddings"], "encode_slide()['embeddings']")
    assert t.is_floating_point(), (
        f"encode_slide()['embeddings']: expected float dtype, got {t.dtype}"
    )
    assert t.ndim in (1, 2), (
        f"encode_slide()['embeddings']: expected 1-D or 2-D tensor, got shape {tuple(t.shape)}"
    )
    # Validate any extra values are tensors
    for key, val in d.items():
        if key != "embeddings":
            assert isinstance(val, torch.Tensor), (
                f"encode_slide()['{key}']: expected Tensor, got {type(val).__name__}"
            )


def check_tile_prediction(output) -> None:
    """predict → dict of numpy arrays."""
    d = _dict(output, "predict()")
    for key, val in d.items():
        assert isinstance(val, np.ndarray), (
            f"predict()['{key}']: expected numpy.ndarray, got {type(val).__name__}"
        )


def check_prediction(model, output) -> None:
    """``predict(image)`` must return the type its model class promises.

    Dispatches on the model class, which is the discriminator in this design.
    It does not check the channel count against the declared names. That is
    deliberate: output shapes are not validated anywhere.

    It does check values against ``output_range`` when a model declares one.
    That is what catches a model returning raw logits while claiming a bounded
    range, which is the mistake the post-activation rule exists to prevent.
    """
    if isinstance(model, DensePredictionModel):
        t = _tensor(output, "predict()")
        assert t.is_floating_point(), f"predict(): expected float dtype, got {t.dtype}"
        assert t.ndim == 4, (
            f"predict(): a dense model must return 4-D [B, C, H, W], "
            f"got shape {tuple(t.shape)}"
        )
        _check_output_range(model, t)
        return

    check_tile_prediction(output)
    for val in output.values():
        _check_output_range(model, val)


def _check_output_range(model, values) -> None:
    """Values must fall within the model's declared ``output_range``, if any.

    Checked only when declared: some tile predictions are labels, not numbers.
    """
    output_range = getattr(model, "output_range", None)
    if output_range is None:
        return
    low, high = output_range
    got_low, got_high = float(values.min()), float(values.max())
    assert low <= got_low and got_high <= high, (
        f"predict() returned values in [{got_low:.3f}, {got_high:.3f}], "
        f"outside the declared output_range {output_range}. "
        f"predict must return final, post-activation output."
    )


def check_image_generation(output) -> None:
    """generate() → non-None."""
    assert output is not None, "ImageGenerationModel.generate() returned None"


def check_decision(output, questions=None) -> None:
    """decide() → dict[str, DecisionResult] with valid shapes and probabilities."""
    d = _dict(output, "decide()")
    assert len(d) > 0, "decide() returned an empty dict"
    q_map = questions if isinstance(questions, dict) else {}
    for name, res in d.items():
        assert isinstance(res, DecisionResult), (
            f"decide()['{name}']: expected DecisionResult, got {type(res).__name__}"
        )
        assert isinstance(res.values, np.ndarray) and res.values.ndim >= 1, (
            f"decide()['{name}'].values: expected >=1-D ndarray, "
            f"got {type(res.values).__name__}"
        )
        batch_size = res.values.shape[0]
        if res.probs is not None:
            assert isinstance(res.probs, np.ndarray), (
                f"decide()['{name}'].probs: expected ndarray, "
                f"got {type(res.probs).__name__}"
            )
            assert res.probs.ndim == 2, (
                f"decide()['{name}'].probs: expected 2-D [B, K], "
                f"got shape {tuple(res.probs.shape)}"
            )
            assert res.probs.shape[0] == batch_size, (
                f"decide()['{name}'].probs batch mismatch: "
                f"{res.probs.shape[0]} vs {batch_size}"
            )
            assert np.isfinite(res.probs).all(), (
                f"decide()['{name}'].probs contains non-finite values"
            )
            assert (res.probs >= -1e-6).all() and (res.probs <= 1.0 + 1e-6).all(), (
                f"decide()['{name}'].probs outside [0, 1]"
            )
            if batch_size > 0:
                row_sums = res.probs.sum(axis=-1)
                assert np.allclose(row_sums, 1.0, atol=1e-3), (
                    f"decide()['{name}'].probs rows do not sum to 1.0: {row_sums}"
                )
            if res.options is not None:
                assert len(res.options) == res.probs.shape[1], (
                    f"decide()['{name}'].options length ({len(res.options)}) != "
                    f"probs.shape[1] ({res.probs.shape[1]})"
                )
        if res.confidence is not None:
            assert isinstance(res.confidence, np.ndarray), (
                f"decide()['{name}'].confidence: expected ndarray"
            )
            assert res.confidence.shape == (batch_size,), (
                f"decide()['{name}'].confidence shape {tuple(res.confidence.shape)} != "
                f"({batch_size},)"
            )
            if res.probs is not None and batch_size > 0:
                assert np.allclose(res.confidence, res.probs.max(axis=-1), atol=1e-4), (
                    f"decide()['{name}'].confidence does not match max(probs)"
                )

        q = q_map.get(name)
        if res.probs is not None and batch_size > 0:
            if isinstance(q, YesNo) or (
                q is None
                and res.options == ("yes", "no")
                and res.values.dtype == np.bool_
            ):
                expected = res.probs[:, 0] >= 0.5
                assert np.array_equal(res.values, expected), (
                    f"decide()['{name}'].values does not match P(yes) >= 0.5"
                )
            elif isinstance(q, Score):
                scale = np.asarray(q.scale_values, dtype=np.float32)
                assert np.isfinite(res.values).all(), (
                    f"decide()['{name}'].values contains non-finite scores"
                )
                lo, hi = float(scale.min()), float(scale.max())
                assert (res.values >= lo - 1e-4).all() and (
                    res.values <= hi + 1e-4
                ).all(), (
                    f"decide()['{name}'].values outside scale [{lo}, {hi}]: "
                    f"{res.values}"
                )
                assert np.allclose(res.values, res.probs @ scale, atol=1e-3), (
                    f"decide()['{name}'].values does not match expected score"
                )
            elif (
                (isinstance(q, Choice) or q is None)
                and res.options is not None
                and (res.values.dtype == object or res.values.dtype.kind in ("U", "S"))
            ):
                for i in range(batch_size):
                    val = res.values[i]
                    assert val in res.options, (
                        f"decide()['{name}'].values[{i}]={val!r} not in options"
                    )
                    val_prob = res.probs[i, res.options.index(val)]
                    assert np.isclose(val_prob, res.probs[i].max(), atol=1e-6), (
                        f"decide()['{name}'].values[{i}]={val!r} is not argmax"
                    )


# ── Dispatch table ────────────────────────────────────────────────────────────

#: ``tile_prediction``/``style_transfer``/``cv_feature`` are absent: their
#: return type follows the model's class, so they go through
#: :func:`check_prediction`, which needs the model rather than just its output.
VALIDATOR: dict = {
    ModelTask.vision: check_vision,
    ModelTask.multimodal: check_multimodal,  # (img_emb, txt_emb)
    ModelTask.segmentation: check_segmentation,
    ModelTask.slide_encoder: check_slide_encoder,
    ModelTask.feature_prediction: check_tile_prediction,
    ModelTask.image_generation: check_image_generation,
    ModelTask.decision: check_decision,
}
