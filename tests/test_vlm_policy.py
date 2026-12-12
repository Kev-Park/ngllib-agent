"""VLM policy: action mapping, history and failure handling (no network, no SDK)."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from ngllib_agent.vlm_policy import ACTIONS, VLMPolicy, pixel_to_cell, system_prompt, to_multidiscrete
from ngllib_agent.wrappers.action import ActionSpec, cell_to_pixel

PROMPT = "You are a connectomic proofreading agent operating a Neuroglancer-style interface.\n"
SPEC = ActionSpec(verbs=6, grid_rows=16, grid_cols=32, pane_x0=0, pane_y0=23, pane_x1=1800, pane_y1=876)


def act(**kw):
    return {"note": "n", "action": "declare", "x": 0, "y": 0, "rx": 0, "ry": 0, "rz": 0, "amount": 0, **kw}


def test_pixel_maps_to_the_cell_whose_centre_is_nearest():
    for cell in (0, 37, 255, 511):
        x, y = cell_to_pixel(cell, SPEC)                    # CSS px
        assert pixel_to_cell(x * 0.5, y * 0.5, SPEC, 0.5) == cell
        assert pixel_to_cell(x, y, SPEC, 1.0) == cell
    assert pixel_to_cell(-50, -50, SPEC, 0.5) == 0          # off-grid clicks clip, never raise
    assert pixel_to_cell(9999, 9999, SPEC, 0.5) == 511


def test_actions_map_onto_the_six_verb_multidiscrete():
    assert to_multidiscrete(act(), SPEC, 0.5).tolist() == [5, 0, 4, 4, 4, 4]
    x, y = cell_to_pixel(100, SPEC)
    assert to_multidiscrete(act(action="move_to", x=int(x / 2), y=int(y / 2)), SPEC, 0.5).tolist() == [0, 100, 4, 4, 4, 4]
    assert to_multidiscrete(act(action="select", x=int(x / 2), y=int(y / 2)), SPEC, 0.5)[0] == 3
    assert to_multidiscrete(act(action="rotate_3d", rx=2, ry=-9, rz=0), SPEC, 0.5).tolist() == [1, 0, 6, 0, 4, 4]
    assert to_multidiscrete(act(action="zoom_3d", amount=-3), SPEC, 0.5).tolist() == [2, 0, 4, 4, 4, 1]
    assert to_multidiscrete(act(action="zoom_2d", amount=99), SPEC, 0.5).tolist() == [4, 0, 4, 4, 4, 8]


class FakeClient:
    """Records requests; replies with queued (stop_reason, text) pairs."""

    def __init__(self, replies):
        self.replies, self.requests = list(replies), []
        self.messages = SimpleNamespace(stream=self._stream)
        self.beta = SimpleNamespace(messages=SimpleNamespace(stream=self._stream))

    def _stream(self, **kw):
        self.requests.append(kw)
        stop, text = self.replies.pop(0)
        content = [SimpleNamespace(type="thinking", thinking="")] + ([SimpleNamespace(type="text", text=text)] if text else [])
        final = SimpleNamespace(stop_reason=stop, content=content, model=kw["model"],
                                usage=SimpleNamespace(input_tokens=10, output_tokens=5, cache_read_input_tokens=0))

        class Stream:
            def __enter__(self):
                return SimpleNamespace(get_final_message=lambda: final)

            def __exit__(self, *exc):
                return False

        return Stream()


def obs():
    return {"image": np.zeros((450, 900, 3), np.uint8), "position": np.array([1.0, 2.0, 3.0]),
            "xs_scale": np.array([1.0]), "proj_scale": np.array([8000.0])}


def test_act_sends_the_frame_and_returns_the_parsed_action():
    c = FakeClient([("end_turn", json.dumps(act(action="zoom_2d", amount=1)))])
    p = VLMPolicy(SPEC, PROMPT, client=c)
    assert p.act(obs()).tolist() == [4, 0, 4, 4, 4, 5]
    req = c.requests[0]
    assert req["fallbacks"] == "default" and req["betas"] == [VLMPolicy.FALLBACK_BETA]
    assert req["output_config"]["format"]["type"] == "json_schema" and req["output_config"]["effort"] == "medium"
    assert "thinking" not in req and "tool_choice" not in req
    kinds = [b["type"] for b in req["messages"][0]["content"]]
    assert kinds == ["image", "text"] and req["system"][0]["text"] == PROMPT.rstrip() + "\n\n" + ACTIONS
    assert p.stats["calls"] == 1 and p.stats["served_by"] == {"claude-opus-5-5": 1}


def test_no_fallback_uses_the_plain_endpoint():
    c = FakeClient([("end_turn", json.dumps(act()))])
    VLMPolicy(SPEC, PROMPT, client=c, fallback=False).act(obs())
    assert "fallbacks" not in c.requests[0] and "betas" not in c.requests[0]


def test_history_marks_a_declare_the_episode_survived_and_reset_clears_it():
    c = FakeClient([("end_turn", json.dumps(act()))] * 2 + [("end_turn", json.dumps(act()))])
    p = VLMPolicy(SPEC, PROMPT, client=c)
    p.act(obs()); p.act(obs())
    text = c.requests[1]["messages"][0]["content"][1]["text"]
    assert "1: declare -> not accepted" in text and text.startswith("Step 2.")
    p.reset({"id": "main-00001"})
    p.act(obs())
    assert "earlier actions" not in c.requests[2]["messages"][0]["content"][1]["text"]


@pytest.mark.parametrize("stop,text", [("refusal", None), ("max_tokens", "{"), ("end_turn", "not json"),
                                       ("end_turn", json.dumps({"action": "fly"}))])
def test_unusable_replies_become_a_counted_no_op(stop, text):
    p = VLMPolicy(SPEC, PROMPT, client=FakeClient([(stop, text)]))
    assert p.act(obs()).tolist() == [2, 0, 4, 4, 4, 4]       # zero zoom: the viewer does not change
    assert p.stats["invalid"] == 1 and p.stats["refusals"] == (stop == "refusal")


def test_oversized_frame_is_refused_before_the_api_would_resize_it():
    big = dict(obs(), image=np.zeros((2600, 5200, 3), np.uint8))
    with pytest.raises(ValueError, match="resized"):
        VLMPolicy(SPEC, PROMPT, client=FakeClient([])).act(big)


def test_needs_the_six_verb_space():
    with pytest.raises(ValueError):
        VLMPolicy(ActionSpec(verbs=5), PROMPT, client=FakeClient([]))


def test_system_prompt_is_the_given_text_plus_the_action_list_only():
    out = system_prompt(PROMPT)
    assert out.startswith(PROMPT.rstrip()) and out.endswith(ACTIONS)
    assert len(out) == len(PROMPT.rstrip()) + 2 + len(ACTIONS)
    assert "crosshair in the 3D pane" in ACTIONS and "2D pane's crosshair" not in ACTIONS
