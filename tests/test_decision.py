"""Unit tests for the DecisionModel base interface, primitives, and PathJevP wrapper."""

from __future__ import annotations

import json

import numpy as np
import pytest
import torch
from contracts import check_decision
from PIL import Image

from lazyslide_models import (
    MODEL_REGISTRY,
    Choice,
    DecisionModel,
    DecisionModelProtocol,
    DecisionResult,
    ModelTask,
    QuestionPrimitive,
    Score,
    YesNo,
    list_models,
)
from lazyslide_models.decision.pathjev import PathJevP, _to_pil_images

# ── Question primitives ──────────────────────────────────────────────────────


def test_question_primitives_are_frozen_and_hashable():
    c = Choice("Tissue?", ["tumor", "normal"], allow_other=True, name="tissue")
    y = YesNo("Necrosis?", name="necrosis")
    s = Score("TIL density?", {0: "none", 1: "mild", 2: "dense"}, name="til")

    assert hash(c) is not None
    assert hash(y) is not None
    assert hash(s) is not None
    assert {c: 1, y: 2, s: 3}[c] == 1

    with pytest.raises(AttributeError):
        c.prompt = "mutated"  # type: ignore[misc]


def test_choice_normalization_and_validation():
    c_list = Choice("Tissue?", ["tumor", "normal"])
    assert c_list.normalized_options() == {"tumor": "tumor", "normal": "normal"}
    assert c_list.primitive is QuestionPrimitive.choice

    c_dict = Choice(
        "Gleason?",
        {"gp3": "Gleason pattern 3", "gp4": "Gleason pattern 4"},
        allow_other=True,
    )
    assert list(c_dict.normalized_options(include_other=False)) == ["gp3", "gp4"]
    opts_with_other = c_dict.normalized_options(include_other=True)
    assert list(opts_with_other) == ["gp3", "gp4", "other"]

    # Reserved "other" collision when allow_other=True
    with pytest.raises(ValueError, match="reserved"):
        Choice("Tissue?", ["tumor", "other"], allow_other=True)

    # Duplicate options
    with pytest.raises(ValueError, match="unique"):
        Choice("Tissue?", ["tumor", "tumor"])

    # Too few options
    with pytest.raises(ValueError, match="at least 2"):
        Choice("Tissue?", ["tumor"])

    # Single option is valid when allow_other=True (2 total candidates)
    c_single = Choice("Tissue?", ["tumor"], allow_other=True)
    assert list(c_single.normalized_options(include_other=True)) == ["tumor", "other"]


def test_score_normalization_and_validation():
    s_list = Score("Grade?", [0, 1, 2, 3])
    assert s_list.scale_values == (0.0, 1.0, 2.0, 3.0)
    assert s_list.option_ids == ("0", "1", "2", "3")
    assert s_list.primitive is QuestionPrimitive.score

    s_map = Score("TIL?", {0: "absent", 1: "mild", 2: "dense"})
    assert s_map.normalized_scale() == {0.0: "absent", 1.0: "mild", 2.0: "dense"}

    # to_dict must be JSON/HDF5-safe (string keys only)
    payload = s_map.to_dict()
    assert all(isinstance(k, str) for k in payload["scale"])
    assert json.loads(json.dumps(payload)) == payload

    with pytest.raises(ValueError, match="at least 2"):
        Score("Grade?", [1])

    with pytest.raises(ValueError, match="unique"):
        Score("Grade?", [1, 1])

    with pytest.raises(TypeError, match="numeric"):
        Score("Grade?", {True: "yes", False: "no"})  # type: ignore[dict-item]


# ── DecisionResult ───────────────────────────────────────────────────────────


def test_decision_result_constructors_and_concat():
    r1 = DecisionResult.from_choice_probs(
        [[0.2, 0.8], [0.9, 0.1]],
        options=["benign", "tumor"],
    )
    assert list(r1.values) == ["tumor", "benign"]
    assert r1.probs.shape == (2, 2)
    assert np.allclose(r1.confidence, [0.8, 0.9])

    r2 = DecisionResult.from_choice_probs(
        [[0.6, 0.4]],
        options=["benign", "tumor"],
    )
    merged = DecisionResult.concat([r1, r2])
    assert list(merged.values) == ["tumor", "benign", "benign"]
    assert merged.probs.shape == (3, 2)
    assert merged.confidence.shape == (3,)

    # YesNo from 1-D P(yes) normalizes to 2-D [B, 2]
    yn = DecisionResult.from_yes_no_probs([0.8, 0.25])
    assert yn.probs.shape == (2, 2)
    assert yn.options == ("yes", "no")
    assert list(yn.values) == [True, False]
    assert np.allclose(yn.confidence, [0.8, 0.75])

    # Score computes expected value sum(s_k * p_k)
    sc = DecisionResult.from_score_probs([[0.0, 0.5, 0.5]], scale_values=[0, 1, 2])
    assert np.allclose(sc.values, [1.5])
    assert np.allclose(sc.confidence, [0.5])


# ── DecisionModel base & protocol ────────────────────────────────────────────


class _DummyDecisionModel(DecisionModel):
    def __init__(self):
        self.model = None  # simulates a remote/API model without nn.Module

    def decide(self, inputs, questions, **kwargs):
        named = self.validate_questions(questions)
        n = len(inputs)
        out = {}
        for name, q in named.items():
            choice = self.lower_to_choice(q)
            opts = tuple(choice.normalized_options(include_other=True))
            probs = np.full((n, len(opts)), 1.0 / len(opts), dtype=np.float32)
            probs[:, 0] += 0.1
            probs /= probs.sum(axis=-1, keepdims=True)
            out[name] = self.unpack_choice_probs(q, probs, opts)
        return out


def test_decision_model_protocol_and_validation():
    m = _DummyDecisionModel()
    assert isinstance(m, DecisionModelProtocol)

    # Non-torch `.to()` and `.try_compile()` must be safe no-ops
    assert m.to("cpu") is m
    m.try_compile()

    # Single question, sequence, and mapping all work
    single_q = Choice("Tissue?", ["tumor", "normal"])
    out_single = m.decide([0, 1], single_q)
    assert list(out_single) == ["q0"]
    check_decision(out_single)

    out_map = m.decide(
        [0, 1],
        {
            "tissue": Choice("Tissue?", ["tumor", "normal"], allow_other=True),
            "necrosis": YesNo("Necrosis?"),
            "til": Score("TIL?", {0: "none", 1: "mild", 2: "dense"}),
        },
    )
    assert set(out_map) == {"tissue", "necrosis", "til"}
    check_decision(out_map)
    assert out_map["tissue"].options == ("tumor", "normal", "other")
    assert out_map["necrosis"].options == ("yes", "no")
    assert out_map["til"].options == ("0", "1", "2")

    # Conflicting name in mapping raises ValueError
    with pytest.raises(ValueError, match="Conflicting"):
        m.validate_questions({"a": YesNo("Necrosis?", name="b")})

    # Unsupported primitive raises NotImplementedError
    class _ChoiceOnly(_DummyDecisionModel):
        supported_primitives = frozenset({QuestionPrimitive.choice})

    with pytest.raises(NotImplementedError, match="yes_no"):
        _ChoiceOnly().validate_questions(YesNo("Necrosis?"))


# ── PathJevP registry, image normalization, and mocked decide() ──────────────


def test_pathjev_registered():
    assert "pathjev-p" in MODEL_REGISTRY
    assert "pathjev-p" in list_models("decision")
    assert "pathjev-p" in list_models(ModelTask.decision)
    assert MODEL_REGISTRY["pathjev-p"] is PathJevP


def test_to_pil_images_normalizes_all_input_types():
    arr = np.zeros((32, 32, 3), dtype=np.uint8)
    pil = Image.fromarray(arr, mode="RGB")

    assert len(_to_pil_images(pil)) == 1
    assert len(_to_pil_images([pil, pil])) == 2
    assert len(_to_pil_images(arr)) == 1
    assert len(_to_pil_images(np.stack([arr, arr]))) == 2
    assert len(_to_pil_images(torch.zeros((3, 32, 32), dtype=torch.uint8))) == 1
    assert len(_to_pil_images(torch.zeros((2, 3, 32, 32), dtype=torch.float32))) == 2
    assert len(_to_pil_images(torch.zeros((2, 32, 32, 3), dtype=torch.uint8))) == 2


def test_pathjev_decide_mocked_and_four_bit_to():
    captured_calls = []

    class _FakePathJev:
        def predict(
            self, image, questions, modality="H&E histopathology", add_other=False
        ):
            captured_calls.append((image, questions, modality, add_other))
            out = []
            for q in questions:
                k = len(q["candidates"])
                probs = {c["id"]: 1.0 / k for c in q["candidates"]}
                # Bias first candidate slightly so argmax is deterministic
                first_id = q["candidates"][0]["id"]
                probs[first_id] += 0.1
                total = sum(probs.values())
                out.append({cid: v / total for cid, v in probs.items()})
            return out

    wrapper = PathJevP.__new__(PathJevP)
    wrapper._pathjev = _FakePathJev()
    wrapper._four_bit = True
    wrapper._device = "cuda:0"
    wrapper.model = torch.nn.Linear(2, 2).eval()

    # 4-bit `.to("cpu")` eviction and same-type `.to("cuda")` must not raise
    assert wrapper.to("cpu") is wrapper
    assert wrapper.to("cuda") is wrapper

    batch = torch.randint(0, 255, (2, 3, 64, 64), dtype=torch.uint8)
    results = wrapper.decide(
        batch,
        {
            "tissue": Choice("Tissue?", ["tumor", "normal"], allow_other=True),
            "necrosis": YesNo("Necrosis?"),
        },
    )
    check_decision(results)
    assert len(captured_calls) == 2
    # add_other=False passed to upstream; "other" only embedded in "tissue"
    _, sent_qs, _, sent_add_other = captured_calls[0]
    assert sent_add_other is False
    assert [c["id"] for c in sent_qs[0]["candidates"]] == ["tumor", "normal", "other"]
    assert [c["id"] for c in sent_qs[1]["candidates"]] == ["yes", "no"]
    assert list(results["tissue"].values) == ["tumor", "tumor"]
    assert list(results["necrosis"].values) == [True, True]


def test_pathjev_to_non_four_bit_updates_device():
    class _FakePathJev:
        device = "cpu"
        head = torch.nn.Linear(2, 2).eval()

    wrapper = PathJevP.__new__(PathJevP)
    wrapper._pathjev = _FakePathJev()
    wrapper._four_bit = False
    wrapper._device = "cpu"
    wrapper.model = torch.nn.Linear(2, 2).eval()

    wrapper.to("cpu")
    assert wrapper._device == "cpu"
    assert wrapper._pathjev.device == "cpu"
