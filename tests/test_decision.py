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
    Question,
    QuestionPrimitive,
    Score,
    YesNo,
    list_models,
)
from lazyslide_models.decision.pathjev import (
    DEFAULT_BASE_REVISION,
    DEFAULT_REVISION,
    PathJevP,
    _load_pathjev_infer_module,
    _to_pil_images,
)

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

    with pytest.raises(TypeError, match="cannot be instantiated directly"):
        Question("bare question")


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

    # NumPy numeric scalars are accepted; non-finite values are rejected
    s_np = Score("Grade?", list(np.arange(3, dtype=np.int64)))
    assert s_np.scale_values == (0.0, 1.0, 2.0)

    with pytest.raises(ValueError, match="finite"):
        Score("Grade?", [float("nan"), 1.0])
    with pytest.raises(ValueError, match="finite"):
        Score("Grade?", {float("inf"): "high", 0.0: "low"})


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


def test_decision_result_logits_tensors_extras_and_errors():
    # 1-D bfloat16 tensors for probs and logits are promoted cleanly
    p = torch.tensor([0.2, 0.8], dtype=torch.bfloat16)
    lg = torch.tensor([-1.0, 1.0], dtype=torch.bfloat16)
    r1 = DecisionResult.from_choice_probs(
        p, ["a", "b"], logits=lg, extras={"idx": np.array([0]), "tag": "b1"}
    )
    r2 = DecisionResult.from_choice_probs(
        [[0.7, 0.3]],
        ["a", "b"],
        logits=[[0.5, -0.5]],
        extras={"idx": np.array([1]), "tag": "b2"},
    )
    assert r1.probs.shape == (1, 2)
    assert r1.logits is not None and r1.logits.shape == (1, 2)
    merged = DecisionResult.concat([r1, r2])
    assert merged.logits is not None and merged.logits.shape == (2, 2)
    assert list(merged.extras["idx"]) == [0, 1]
    assert merged.extras["tag"] == ["b1", "b2"]

    # Mismatched logits shape raises ValueError
    with pytest.raises(ValueError, match="logits"):
        DecisionResult.from_choice_probs([[0.2, 0.8]], ["a", "b"], logits=[[1.0]])

    # Empty options raises ValueError
    with pytest.raises(ValueError, match="empty"):
        DecisionResult.from_choice_probs([], [])

    # Inconsistent optional fields in concat raises ValueError
    r_no_logits = DecisionResult.from_choice_probs([[0.7, 0.3]], ["a", "b"])
    with pytest.raises(ValueError, match="inconsistent 'logits'"):
        DecisionResult.concat([r1, r_no_logits])


def test_unpack_choice_probs_yes_no_order_and_1d():
    q = YesNo("Necrosis?")

    # 1-D single-item vector [0.8, 0.2] must unpack as batch size 1, NOT 2
    r_1d = DecisionModel.unpack_choice_probs(q, [0.8, 0.2], ("yes", "no"))
    assert r_1d.probs.shape == (1, 2)
    assert list(r_1d.values) == [True]
    assert np.allclose(r_1d.probs, [[0.8, 0.2]])

    # Reversed ("no", "yes") option order must reorder both probs and logits
    r_rev = DecisionModel.unpack_choice_probs(
        q,
        [[0.2, 0.8], [0.9, 0.1]],
        ("no", "yes"),
        logits=[[-1.0, 2.0], [3.0, -2.0]],
    )
    assert r_rev.options == ("yes", "no")
    assert list(r_rev.values) == [True, False]
    assert np.allclose(r_rev.probs, [[0.8, 0.2], [0.1, 0.9]])
    assert r_rev.logits is not None
    assert np.allclose(r_rev.logits, [[2.0, -1.0], [-2.0, 3.0]])

    with pytest.raises(ValueError, match="yes.*no"):
        DecisionModel.unpack_choice_probs(q, [[0.5, 0.5]], ("a", "b"))


# ── DecisionModel base & protocol ────────────────────────────────────────────


class _DummyDecisionModel(DecisionModel):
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

    # bfloat16 tensor and bicubic float overshoot [-0.02, 1.02]
    bf16 = torch.full((3, 16, 16), 0.5, dtype=torch.bfloat16)
    bf16_pil = _to_pil_images(bf16)
    assert len(bf16_pil) == 1
    assert 120 <= np.asarray(bf16_pil[0]).mean() <= 135

    overshoot = np.full((16, 16, 3), 0.8, dtype=np.float32)
    overshoot[0, 0, 0] = -0.02
    overshoot[0, 0, 1] = 1.02
    overshoot_pil = _to_pil_images(overshoot)
    assert np.asarray(overshoot_pil[0]).mean() > 180

    # Sequence of 4-D batches flattens without truncating
    nested = [
        torch.zeros((2, 3, 16, 16), dtype=torch.uint8),
        torch.zeros((3, 3, 16, 16), dtype=torch.uint8),
    ]
    assert len(_to_pil_images(nested)) == 5

    # Empty 4-D batches raise ValueError
    with pytest.raises(ValueError, match="empty"):
        _to_pil_images(torch.empty((0, 3, 16, 16), dtype=torch.uint8))
    with pytest.raises(ValueError, match="empty"):
        _to_pil_images(np.empty((0, 16, 16, 3), dtype=np.uint8))

    # PathJevP.get_transform() output feeds cleanly into _to_pil_images()
    wrapper = PathJevP.__new__(PathJevP)
    transformed = wrapper.get_transform()(pil)
    pils = _to_pil_images(transformed)
    assert len(pils) == 1 and pils[0].size == (896, 896)


def test_load_pathjev_infer_module_errors_and_cleanup(tmp_path):
    import sys

    with pytest.raises(FileNotFoundError, match="pathjev_infer"):
        _load_pathjev_infer_module(tmp_path)

    broken = tmp_path / "pathjev_infer.py"
    broken.write_text("raise RuntimeError('boom')\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="boom"):
        _load_pathjev_infer_module(tmp_path)
    assert "_lazyslide_pathjev_infer" not in sys.modules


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

    # 4-bit same-device `.to("cuda")` / `.to("cuda:0")` is a silent no-op;
    # `.to("cpu")` warns and remains safe for eviction; mismatched GPU raises.
    assert wrapper.to("cuda") is wrapper
    assert wrapper.to("cuda:0") is wrapper
    with pytest.warns(UserWarning, match="4-bit quantized PathJevP"):
        assert wrapper.to("cpu") is wrapper
    with pytest.raises(RuntimeError, match="Cannot move 4-bit"):
        wrapper.to("cuda:1")

    batch = torch.randint(0, 255, (2, 3, 64, 64), dtype=torch.uint8)
    with pytest.raises(TypeError, match="unexpected keyword"):
        wrapper.decide(batch, YesNo("Necrosis?"), add_other=True)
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


def test_decision_result_rejects_invalid_probabilities():
    with pytest.raises(ValueError, match="finite"):
        DecisionResult.from_choice_probs([[float("nan"), 0.5]], ["a", "b"])
    with pytest.raises(ValueError, match="sum to 1"):
        DecisionResult.from_choice_probs([[0.6, 0.6]], ["a", "b"])
    with pytest.raises(ValueError, match="within \\[0, 1\\]"):
        DecisionResult.from_choice_probs([[-0.2, 1.2]], ["a", "b"])
    with pytest.raises(ValueError, match="sum to 1"):
        DecisionResult.from_score_probs([[0.9, 0.9, 0.9]], scale_values=[0, 1, 2])
    with pytest.raises(ValueError, match="within \\[0, 1\\]"):
        DecisionResult.from_yes_no_probs([1.5])
    with pytest.raises(ValueError, match="finite"):
        DecisionResult.from_yes_no_probs([float("nan")])


def test_unpack_choice_probs_score_reorders_options():
    q = Score("TIL?", {0: "absent", 1: "mild", 2: "dense"})
    # Canonical order ("0", "1", "2") with probs [0.7, 0.3, 0.0] -> expected value 0.3
    r_canon = DecisionModel.unpack_choice_probs(
        q,
        [[0.7, 0.3, 0.0]],
        ("0", "1", "2"),
        logits=[[2.0, 1.0, -3.0]],
    )
    # Reversed order ("2", "1", "0") with same distribution [0.0, 0.3, 0.7] -> still 0.3
    r_rev = DecisionModel.unpack_choice_probs(
        q,
        [[0.0, 0.3, 0.7]],
        ("2", "1", "0"),
        logits=[[-3.0, 1.0, 2.0]],
    )
    assert r_rev.options == ("0", "1", "2")
    assert np.allclose(r_rev.values, [0.3])
    assert np.allclose(r_rev.values, r_canon.values)
    assert np.allclose(r_rev.probs, r_canon.probs)
    assert r_rev.logits is not None and r_canon.logits is not None
    assert np.allclose(r_rev.logits, r_canon.logits)

    # 1-D vector promotion works for Score too
    r_1d = DecisionModel.unpack_choice_probs(q, [0.0, 0.3, 0.7], ("2", "1", "0"))
    assert r_1d.probs.shape == (1, 3)
    assert np.allclose(r_1d.values, [0.3])

    with pytest.raises(ValueError, match="Score unpack"):
        DecisionModel.unpack_choice_probs(q, [[0.5, 0.5, 0.0]], ("a", "b", "c"))


def test_check_decision_catches_inconsistent_results():
    # Row sum != 1
    bad_sum = DecisionResult(
        values=np.asarray(["a"], dtype=object),
        probs=np.asarray([[0.8, 0.8]], dtype=np.float32),
        confidence=np.asarray([0.8], dtype=np.float32),
        options=("a", "b"),
    )
    with pytest.raises(AssertionError, match="sum to 1"):
        check_decision({"q": bad_sum})

    # Choice value != argmax
    bad_argmax = DecisionResult(
        values=np.asarray(["a"], dtype=object),
        probs=np.asarray([[0.2, 0.8]], dtype=np.float32),
        confidence=np.asarray([0.8], dtype=np.float32),
        options=("a", "b"),
    )
    with pytest.raises(AssertionError, match="not argmax"):
        check_decision({"q": bad_argmax}, questions={"q": Choice("Q?", ["a", "b"])})

    # Score value outside declared scale
    bad_score = DecisionResult(
        values=np.asarray([5.0], dtype=np.float32),
        probs=np.asarray([[0.5, 0.5]], dtype=np.float32),
        confidence=np.asarray([0.5], dtype=np.float32),
        options=("0", "1"),
    )
    with pytest.raises(AssertionError, match="outside scale"):
        check_decision({"q": bad_score}, questions={"q": Score("S?", [0, 1])})


def test_to_pil_images_rejects_ambiguous_dtypes_and_scales():
    # uint16 must raise TypeError rather than silently wrapping
    with pytest.raises(TypeError, match="uint8"):
        _to_pil_images(np.zeros((16, 16, 3), dtype=np.uint16))

    # [0, 255] float images must raise ValueError rather than mis-scaling
    with pytest.raises(ValueError, match="scaled to \\[0, 1\\]"):
        _to_pil_images(np.full((16, 16, 3), 128.0, dtype=np.float32))

    # ImageNet-normalized float tensors must raise ValueError
    with pytest.raises(ValueError, match="scaled to \\[0, 1\\]"):
        _to_pil_images(torch.full((3, 16, 16), -2.0, dtype=torch.float32))

    # Non-finite float images must raise ValueError
    bad = np.zeros((16, 16, 3), dtype=np.float32)
    bad[0, 0, 0] = float("nan")
    with pytest.raises(ValueError, match="non-finite"):
        _to_pil_images(bad)


def test_pathjev_revisions_are_pinned_commit_shas():
    for sha in (DEFAULT_REVISION, DEFAULT_BASE_REVISION):
        assert len(sha) == 40
        int(sha, 16)
