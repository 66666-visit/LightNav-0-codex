"""CPU tests for the standalone ICVP annotator and parser."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

from lightnav.perception import icvp

INSTRUCTION = (
    "Walk past the red sofa and stop at the wooden door with an EXIT sign."
)


def _target(**overrides: object) -> dict[str, object]:
    target: dict[str, object] = {
        "instruction_span": "red sofa",
        "status": "full_match",
        "observed_object": "sofa",
        "confirmed_attributes": ["red"],
        "confirmed_relations": ["against the white wall"],
        "observed_text": None,
        "bbox_2d": [10, 20, 300, 400],
        "sector": "left",
        "visual_evidence": "a crimson three-seat sofa against the white wall",
    }
    target.update(overrides)
    return target


def _raw(*targets: dict[str, object], **top: object) -> str:
    return json.dumps({"targets": list(targets), **top})


def test_fixed_prompt_is_byte_for_byte_the_supplied_text() -> None:
    expected = """You are an instruction-conditioned visual evidence annotator.

You receive one RGB image and one navigation instruction.

The instruction tells you what to look for, but it is NOT visual evidence.

Identify up to three visual landmark descriptions directly from the instruction. Preserve each target phrase verbatim.

Inspect the image independently for each target.

Only report facts supported by visible image content.

Separate object identity, visual attributes, spatial relations and readable text.

Never copy an attribute or text from the instruction unless it is independently visible in the image.

If an object is visible but its requested attribute cannot be verified, return partial_match.

If evidence is ambiguous, return uncertain.

If no relevant evidence appears in the current image, return not_in_current_view.

For every visible target, provide a valid approximate 2D bounding box normalized to 0-1000.

OCR must contain only exactly readable text.

Do not infer objects outside the current image.

Do not generate navigation actions or movement recommendations.

Return JSON only."""
    assert icvp.ICVP_PROMPT == expected
    assert icvp.SYSTEM_PROMPT_SHA256 == hashlib.sha256(expected.encode()).hexdigest()
    assert icvp.SYSTEM_PROMPT_SHA256 == (
        "ffb506172a78abfaf5ceb6f6d367b9c8ac2c5d295770e11e814f4586f39fbb1b"
    )
    assert icvp.PROMPT_SHA256 == hashlib.sha256(
        (expected + "\n\n" + icvp.OUTPUT_CONTRACT).encode()
    ).hexdigest()
    assert icvp.PROMPT_SHA256 == (
        "c3e7a3d682dd0c63f3df71ef3ddeecd364e1889610d731248de4d8e8875b5482"
    )
    for key in icvp.TARGET_KEYS:
        assert f'"{key}"' in icvp.OUTPUT_CONTRACT


def test_build_messages_keeps_system_prompt_and_full_instruction() -> None:
    image = Image.new("RGB", (8, 6), (1, 2, 3))
    messages = icvp.build_messages(image, INSTRUCTION)
    assert messages[0] == {"role": "system", "content": icvp.ICVP_PROMPT}
    user = messages[1]
    assert user["role"] == "user"
    assert user["content"][0] == {"type": "image", "image": image}
    text = user["content"][1]["text"]
    assert icvp.OUTPUT_CONTRACT in text
    assert text.endswith(INSTRUCTION)
    with pytest.raises(ValueError):
        icvp.build_messages(image, "   ")
    with pytest.raises(ValueError):
        icvp.build_messages(None, INSTRUCTION)


def test_parser_accepts_complete_target_and_normalises_sector() -> None:
    parsed = icvp.parse_icvp_output(
        _raw(_target(sector="LEFT")), INSTRUCTION
    )
    assert parsed.target_count == 1
    target = parsed.targets[0]
    assert target.status == "full_match"
    assert target.instruction_span == "red sofa"
    assert target.observed_object == "sofa"
    assert target.confirmed_attributes == ("red",)
    assert target.confirmed_relations == ("against the white wall",)
    assert target.bbox_2d == (10.0, 20.0, 300.0, 400.0)
    assert target.sector == "left"
    assert parsed.diagnostics == ()


def test_invalid_sector_is_nulled_with_a_diagnostic() -> None:
    parsed = icvp.parse_icvp_output(
        _raw(_target(sector="above")), INSTRUCTION
    )
    assert parsed.targets[0].sector is None
    assert any("stored as null" in note for note in parsed.diagnostics)


def test_embedded_instruction_copy_is_rejected() -> None:
    parsed = icvp.parse_icvp_output(
        _raw(_target(visual_evidence="The image shows: " + INSTRUCTION)),
        INSTRUCTION,
    )
    target = parsed.targets[0]
    assert target.status == "uncertain"
    assert target.visual_evidence is None
    assert any("copies the instruction" in note for note in parsed.diagnostics)


def test_prohibited_navigation_and_distance_wording_is_cleared() -> None:
    parsed = icvp.parse_icvp_output(
        _raw(
            _target(
                visual_evidence="move forward 3 m and turn left at the sofa"
            )
        ),
        INSTRUCTION,
    )
    target = parsed.targets[0]
    assert target.status == "uncertain"
    assert target.visual_evidence is None
    assert any("prohibited navigation" in note for note in parsed.diagnostics)

    parsed = icvp.parse_icvp_output(
        _raw(_target(confirmed_relations=["3 m ahead"])), INSTRUCTION
    )
    assert parsed.targets[0].confirmed_relations == ()
    assert parsed.targets[0].status == "full_match"
    assert any("prohibited navigation" in note for note in parsed.diagnostics)


def test_content_screen_keeps_object_size_and_sign_text() -> None:
    parsed = icvp.parse_icvp_output(
        _raw(
            _target(
                observed_object="stop sign",
                visual_evidence="a 2 m wide stop sign at the corner",
            )
        ),
        INSTRUCTION,
    )
    target = parsed.targets[0]
    assert target.status == "full_match"
    assert target.observed_object == "stop sign"
    assert target.visual_evidence == "a 2 m wide stop sign at the corner"

    parsed = icvp.parse_icvp_output(
        _raw(
            _target(
                observed_object="distance marker",
                visual_evidence="a yellow distance marker on the wall",
            )
        ),
        INSTRUCTION,
    )
    assert parsed.targets[0].observed_object == "distance marker"
    assert parsed.targets[0].status == "full_match"

    parsed = icvp.parse_icvp_output(
        _raw(
            _target(
                observed_object="bus stop",
                visual_evidence="a bus stop at the corner",
            )
        ),
        INSTRUCTION,
    )
    assert parsed.targets[0].observed_object == "bus stop"
    assert parsed.targets[0].status == "full_match"


def test_ocr_text_keeps_readable_unknown_word_but_nulls_unreadable() -> None:
    parsed = icvp.parse_icvp_output(
        _raw(_target(observed_text="UNKNOWN")), INSTRUCTION
    )
    assert parsed.targets[0].observed_text == "UNKNOWN"
    parsed = icvp.parse_icvp_output(
        _raw(_target(observed_text="unreadable")), INSTRUCTION
    )
    assert parsed.targets[0].observed_text is None


def test_visible_target_with_no_confirmed_fields_is_uncertain() -> None:
    parsed = icvp.parse_icvp_output(
        _raw(
            _target(
                status="full_match",
                observed_object=None,
                confirmed_attributes=[],
                confirmed_relations=[],
                observed_text=None,
            )
        ),
        INSTRUCTION,
    )
    target = parsed.targets[0]
    assert target.status == "uncertain"
    assert any("no confirmed object" in note for note in parsed.diagnostics)

    parsed = icvp.parse_icvp_output(
        _raw(
            _target(
                status="partial_match",
                observed_object=None,
                confirmed_attributes=[],
                confirmed_relations=[],
                observed_text=None,
            )
        ),
        INSTRUCTION,
    )
    assert parsed.targets[0].status == "uncertain"


def test_parser_accepts_markdown_fence_prose_and_bare_list() -> None:
    raw = _raw(_target())
    fenced = "```json\n" + raw + "\n```"
    assert icvp.parse_icvp_output(fenced, INSTRUCTION).target_count == 1
    prose = "The annotation is:\n" + raw + "\nEnd."
    assert icvp.parse_icvp_output(prose, INSTRUCTION).target_count == 1
    bare = json.dumps([_target()])
    assert icvp.parse_icvp_output(bare, INSTRUCTION).target_count == 1
    wrapped_object = json.dumps({"targets": _target()})
    assert icvp.parse_icvp_output(wrapped_object, INSTRUCTION).target_count == 1


def test_invalid_json_retains_raw_output() -> None:
    raw = "not json at all"
    with pytest.raises(icvp.ICVPParseError) as caught:
        icvp.parse_icvp_output(raw, INSTRUCTION)
    assert caught.value.raw_output == raw


def test_missing_targets_field_is_an_error() -> None:
    with pytest.raises(icvp.ICVPParseError):
        icvp.parse_icvp_output('{"objects": []}', INSTRUCTION)


def test_span_must_be_verbatim_and_duplicates_are_dropped() -> None:
    parsed = icvp.parse_icvp_output(
        _raw(
            _target(instruction_span="green lamp"),
            _target(),
            _target(),
        ),
        INSTRUCTION,
    )
    assert parsed.target_count == 1
    assert any("not a verbatim" in note for note in parsed.diagnostics)
    assert any("duplicates" in note for note in parsed.diagnostics)


def test_at_most_three_valid_targets_are_kept() -> None:
    instruction = (
        "Walk past the red sofa, the wooden door, the EXIT sign and the blue chair."
    )
    parsed = icvp.parse_icvp_output(
        _raw(
            _target(instruction_span="red sofa"),
            _target(instruction_span="wooden door", observed_object="door"),
            _target(instruction_span="EXIT sign", observed_object="sign"),
            _target(instruction_span="blue chair", observed_object="chair"),
        ),
        instruction,
    )
    assert parsed.target_count == 3
    assert [target.instruction_span for target in parsed.targets] == [
        "red sofa",
        "wooden door",
        "EXIT sign",
    ]
    assert any("only the first 3" in note for note in parsed.diagnostics)


def test_visible_target_without_bbox_is_downgraded_and_evidence_kept() -> None:
    parsed = icvp.parse_icvp_output(
        _raw(_target(bbox_2d=None)), INSTRUCTION
    )
    target = parsed.targets[0]
    assert target.status == "uncertain"
    assert target.bbox_2d is None
    assert target.visual_evidence is not None
    assert any("no valid bbox" in note for note in parsed.diagnostics)


def test_visible_target_without_evidence_is_downgraded_and_bbox_kept() -> None:
    parsed = icvp.parse_icvp_output(
        _raw(_target(visual_evidence=None)), INSTRUCTION
    )
    target = parsed.targets[0]
    assert target.status == "uncertain"
    assert target.bbox_2d == (10.0, 20.0, 300.0, 400.0)
    assert target.visual_evidence is None
    assert any("no visual_evidence" in note for note in parsed.diagnostics)


def test_invalid_bbox_is_downgraded() -> None:
    parsed = icvp.parse_icvp_output(
        _raw(_target(bbox_2d=[0, 0, 0, 100])), INSTRUCTION
    )
    target = parsed.targets[0]
    assert target.status == "uncertain"
    assert target.bbox_2d is None
    assert any("positive width" in note for note in parsed.diagnostics)


def test_instruction_copy_is_never_visual_evidence() -> None:
    copied = icvp.parse_icvp_output(
        _raw(_target(visual_evidence="red sofa")), INSTRUCTION
    )
    assert copied.targets[0].status == "uncertain"
    assert copied.targets[0].visual_evidence is None
    assert any("copies the instruction" in note for note in copied.diagnostics)

    clause = icvp.parse_icvp_output(
        _raw(_target(visual_evidence="walk past the red sofa")), INSTRUCTION
    )
    assert clause.targets[0].status == "uncertain"

    short_copy = icvp.parse_icvp_output(
        _raw(_target(visual_evidence="the red sofa")), INSTRUCTION
    )
    assert short_copy.targets[0].status == "uncertain"

    embedded_clause = icvp.parse_icvp_output(
        _raw(_target(visual_evidence="the view shows walk past the red sofa")),
        INSTRUCTION,
    )
    assert embedded_clause.targets[0].status == "uncertain"

    independent = icvp.parse_icvp_output(
        _raw(_target(visual_evidence="a red sofa beside a bright window")),
        INSTRUCTION,
    )
    assert independent.targets[0].status == "full_match"
    assert independent.targets[0].visual_evidence is not None


def test_not_in_current_view_clears_every_visual_field() -> None:
    parsed = icvp.parse_icvp_output(
        _raw(
            _target(
                status="NOT IN CURRENT VIEW",
                observed_object="sofa",
                bbox_2d=[1, 2, 3, 4],
                visual_evidence="something",
            )
        ),
        INSTRUCTION,
    )
    target = parsed.targets[0]
    assert target.status == "not_in_current_view"
    assert target.observed_object is None
    assert target.confirmed_attributes == ()
    assert target.confirmed_relations == ()
    assert target.observed_text is None
    assert target.bbox_2d is None
    assert target.sector is None
    assert target.visual_evidence is None
    assert any("visual fields cleared" in note for note in parsed.diagnostics)


def test_not_in_current_view_stays_not_in_view_even_with_copied_evidence() -> None:
    parsed = icvp.parse_icvp_output(
        _raw(
            _target(
                status="not_in_current_view",
                visual_evidence=INSTRUCTION,
                bbox_2d=[1, 2, 3, 4],
            )
        ),
        INSTRUCTION,
    )
    target = parsed.targets[0]
    assert target.status == "not_in_current_view"
    assert target.bbox_2d is None
    assert target.visual_evidence is None


def test_unknown_model_fields_are_dropped_including_actions() -> None:
    raw = _raw(
        _target(action="turn left", distance_m=3.0, world_xyz=[1, 2, 3]),
        navigation_action="move forward",
    )
    parsed = icvp.parse_icvp_output(raw, INSTRUCTION)
    assert parsed.target_count == 1
    dumped = parsed.targets[0].to_dict()
    assert tuple(dumped) == icvp.TARGET_KEYS
    assert "action" not in dumped
    assert "navigation_action" not in json.dumps(dumped)
    assert any("unknown fields dropped" in note for note in parsed.diagnostics)


def test_ocr_and_null_like_text_are_normalised() -> None:
    parsed = icvp.parse_icvp_output(
        _raw(_target(observed_text="Unreadable")), INSTRUCTION
    )
    assert parsed.targets[0].observed_text is None
    parsed = icvp.parse_icvp_output(
        _raw(_target(observed_text="illegible")), INSTRUCTION
    )
    assert parsed.targets[0].observed_text is None
    parsed = icvp.parse_icvp_output(
        _raw(_target(observed_text="EXIT")), INSTRUCTION
    )
    assert parsed.targets[0].observed_text == "EXIT"


def test_partial_match_without_confirmed_fields_is_flagged_but_kept() -> None:
    parsed = icvp.parse_icvp_output(
        _raw(
            _target(
                status="partial_match",
                confirmed_attributes=[],
                confirmed_relations=[],
            )
        ),
        INSTRUCTION,
    )
    assert parsed.targets[0].status == "partial_match"
    assert any("partial_match" in note for note in parsed.diagnostics)


def test_target_dataclass_enforces_visible_and_not_visible_invariants() -> None:
    with pytest.raises(ValueError):
        icvp.ICVPTarget(
            instruction_span="red sofa",
            status="full_match",
            bbox_2d=None,
            visual_evidence="a sofa",
        )
    with pytest.raises(ValueError):
        icvp.ICVPTarget(
            instruction_span="red sofa",
            status="not_in_current_view",
            observed_object="sofa",
        )


def test_model_import_is_lazy() -> None:
    root = Path(__file__).resolve().parents[2]
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(
        filter(None, [str(root / "src"), env.get("PYTHONPATH", "")])
    )
    code = (
        "import sys; import lightnav.perception.icvp; "
        "import lightnav.perception.icvp_batch; "
        "print('torch' in sys.modules, 'transformers' in sys.modules)"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=root,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "False False"


class _FakeTensor:
    def __init__(self, values: list[int]) -> None:
        self.values = values
        self.shape = (len(values),)
        self.target: object = None

    def to(self, target: object) -> _FakeTensor:
        self.target = target
        return self

    def __getitem__(self, item: slice) -> list[int]:
        return self.values[item]


class _FakeInputs(dict):
    def __init__(self, values: dict[str, object]) -> None:
        super().__init__(values)
        self.target: object = None

    def to(self, target: object) -> _FakeInputs:
        self.target = target
        return self


class _FakeTokenizer:
    pad_token_id = 0

    def decode(self, tokens: list[int], skip_special_tokens: bool = True) -> str:
        assert skip_special_tokens is True
        return "decoded:" + ",".join(str(token) for token in tokens)


class _FakeProcessor:
    def __init__(self) -> None:
        self.tokenizer = _FakeTokenizer()
        self.messages: object = None
        self.template_kwargs: dict[str, object] = {}

    def apply_chat_template(self, messages: list[dict], **kwargs: object) -> _FakeInputs:
        self.messages = messages
        self.template_kwargs = kwargs
        return _FakeInputs({
            "input_ids": _FakeTensor([1, 2, 3]),
            "pixel_values": _FakeTensor([4]),
        })


class _FakeModel:
    def __init__(self) -> None:
        self.generation_config = SimpleNamespace(pad_token_id=None)
        self.device: object = None
        self.eval_called = False
        self.generate_calls = 0
        self.generate_kwargs: dict[str, object] | None = None

    def to(self, device: object) -> _FakeModel:
        self.device = device
        return self

    def eval(self) -> _FakeModel:
        self.eval_called = True
        return self

    def generate(self, **kwargs: object) -> list[list[int]]:
        self.generate_calls += 1
        self.generate_kwargs = kwargs
        return [[10, 11, 12, 13]]


def _fake_torch() -> SimpleNamespace:
    @contextmanager
    def inference_mode():
        yield

    return SimpleNamespace(
        bfloat16="bfloat16",
        float16="float16",
        float32="float32",
        cuda=SimpleNamespace(is_available=lambda: True),
        inference_mode=inference_mode,
    )


def test_local_loader_passes_local_files_only_and_moves_model(tmp_path: Path) -> None:
    processor = _FakeProcessor()
    model = _FakeModel()
    calls: dict[str, object] = {}

    class RecordingProcessor:
        @classmethod
        def from_pretrained(cls, path: str, **kwargs: object) -> _FakeProcessor:
            calls["processor_path"] = path
            calls["processor_kwargs"] = kwargs
            return processor

    class RecordingModel:
        @classmethod
        def from_pretrained(cls, path: str, **kwargs: object) -> _FakeModel:
            calls["model_path"] = path
            calls["model_kwargs"] = kwargs
            return model

    loaded = icvp.load_local_qwen3vl(
        tmp_path,
        device="cuda",
        dtype="bfloat16",
        modules={
            "torch": _fake_torch(),
            "AutoProcessor": RecordingProcessor,
            "AutoModel": RecordingModel,
        },
    )
    assert loaded.processor is processor
    assert loaded.model is model
    assert loaded.device == "cuda"
    assert loaded.torch_dtype == "bfloat16"
    assert calls["processor_path"] == str(tmp_path.resolve())
    assert calls["model_path"] == str(tmp_path.resolve())
    assert calls["processor_kwargs"] == {"local_files_only": True}
    assert calls["model_kwargs"] == {
        "local_files_only": True,
        "dtype": "bfloat16",
    }
    assert model.device == "cuda"
    assert model.eval_called is True
    assert model.generation_config.pad_token_id == 0


def test_local_loader_rejects_missing_path_and_unavailable_cuda(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        icvp.load_local_qwen3vl(tmp_path / "missing")

    torch = _fake_torch()
    torch.cuda = SimpleNamespace(is_available=lambda: False)
    with pytest.raises(RuntimeError, match="cuda"):
        icvp.load_local_qwen3vl(
            tmp_path,
            device="cuda",
            modules={
                "torch": torch,
                "AutoProcessor": object,
                "AutoModel": object,
            },
        )


def test_backend_performs_one_generate_and_returns_decoded_text(tmp_path: Path) -> None:
    processor = _FakeProcessor()
    model = _FakeModel()
    torch = _fake_torch()
    loaded = icvp.LoadedQwen3VL(
        processor=processor,
        model=model,
        torch=torch,
        device="cuda",
        torch_dtype="bfloat16",
        model_path=str(tmp_path),
    )
    backend = icvp.Qwen3VLBackend(
        tmp_path,
        device="cuda",
        dtype="bfloat16",
        max_new_tokens=64,
        _loader=lambda *args, **kwargs: loaded,
    )
    image = Image.new("RGB", (6, 4), (9, 8, 7))
    output = backend.annotate(image, INSTRUCTION)
    assert output.raw_text == "decoded:13"
    assert output.latency_ms >= 0.0
    assert model.generate_calls == 1
    assert model.generate_kwargs is not None
    assert model.generate_kwargs["max_new_tokens"] == 64
    assert model.generate_kwargs["do_sample"] is False
    assert processor.template_kwargs["tokenize"] is True
    assert processor.template_kwargs["add_generation_prompt"] is True
    assert processor.template_kwargs["return_dict"] is True
    assert processor.template_kwargs["return_tensors"] == "pt"
    assert processor.messages[0]["content"] == icvp.ICVP_PROMPT
    sent_image = processor.messages[1]["content"][0]["image"]
    assert sent_image.tobytes() == image.tobytes()
    assert "pixel_values" in model.generate_kwargs
    assert model.generate_kwargs["pixel_values"].target == "bfloat16"


def test_backend_rejects_missing_local_model_path(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        icvp.Qwen3VLBackend(tmp_path / "missing")
