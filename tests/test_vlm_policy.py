"""VLM policy: reply parsing, action mapping, the step turns (no network, no SDK)."""

import os
from types import SimpleNamespace

import numpy as np
import pytest

from ngllib_agent.vlm_policy import VERBS, VLMPolicy, parse_action, pixel_to_cell, step_text, to_multidiscrete
from ngllib_agent.wrappers.action import ActionSpec, cell_to_pixel

PROMPT = "You are a proofreading agent.\n\nThese are the available actions:\n- declare\n"
SPEC = ActionSpec(verbs=6, grid_rows=16, grid_cols=32, pane_x0=0, pane_y0=23, pane_x1=1800, pane_y1=876)


def test_pixel_maps_to_the_cell_whose_centre_is_nearest():
    for cell in (0, 37, 255, 511):
        x, y = cell_to_pixel(cell, SPEC)                    # CSS px
        assert pixel_to_cell(x * 0.5, y * 0.5, SPEC, 0.5) == cell
        assert pixel_to_cell(x, y, SPEC, 1.0) == cell
    assert pixel_to_cell(-50, -50, SPEC, 0.5) == 0          # off-grid clicks clip, never raise
    assert pixel_to_cell(9999, 9999, SPEC, 0.5) == 511


def test_actions_map_onto_the_six_verb_multidiscrete():
    assert to_multidiscrete("declare", [], SPEC, 0.5).tolist() == [5, 0, 4, 4, 4, 4]
    x, y = cell_to_pixel(100, SPEC)
    assert to_multidiscrete("move_to", [int(x / 2), int(y / 2)], SPEC, 0.5).tolist() == [0, 100, 4, 4, 4, 4]
    assert to_multidiscrete("select", [int(x / 2), int(y / 2)], SPEC, 0.5)[0] == 3
    assert to_multidiscrete("rotate_3d", [2, -9, 0], SPEC, 0.5).tolist() == [1, 0, 6, 0, 4, 4]
    assert to_multidiscrete("zoom_3d", [-3], SPEC, 0.5).tolist() == [2, 0, 4, 4, 4, 1]
    assert to_multidiscrete("zoom_2d", [99], SPEC, 0.5).tolist() == [4, 0, 4, 4, 4, 8]


@pytest.mark.parametrize("reply,want", [
    ("I see a merge.\nmove_to 412 230", ("move_to", [412, 230])),
    ("thinking about declare here\n\n`rotate_3d 1 0 -2`\n", ("rotate_3d", [1, 0, -2])),
    ("**select(40, 300)**", ("select", [40, 300])),
    ("Action: zoom_2d 2", ("zoom_2d", [2])),
    ("declare", ("declare", [])),
    ("move_to 412 230\nThat should do it.", None),          # the action must be on the last line
    ("move_to 412", None),                                   # wrong argument count
    ("zoom_3d two", None),
    ("", None),
])
def test_parse_action_reads_only_the_last_line(reply, want):
    assert parse_action(reply) == want


def obs(z=3.0):
    return {"image": np.zeros((450, 900, 3), np.uint8), "position": np.array([1.0, 2.0, z], np.float32),
            "xs_scale": np.array([1.0], np.float32), "orientation": np.array([0.0, 0.1, 0.2], np.float32),
            "proj_scale": np.array([8000.0], np.float32)}


def test_step_text_is_the_step_outputs_and_nothing_else():
    assert step_text(obs(), None) == ("observation:\n  image: (attached)\n  position: [1.0, 2.0, 3.0]\n"
                                      "  xs_scale: [1.0]\n  orientation: [0.0, 0.1, 0.2]\n  proj_scale: [8000.0]")
    after = step_text(obs(), (-0.02, False, True))
    assert after.endswith("reward: -0.02\nterminated: false\ntruncated: true")


class FakeClient:
    """Records requests and uploads; replies with queued (stop_reason, text) pairs."""

    def __init__(self, replies):
        self.replies, self.requests, self.uploads = list(replies), [], []
        self.messages = SimpleNamespace(stream=self._stream)
        self.files = SimpleNamespace(upload=self._upload)

    def _upload(self, file, expires_in_seconds):
        self.uploads.append((file[0], file[2], expires_in_seconds))
        return SimpleNamespace(id=f"file_{len(self.uploads)}")

    def _stream(self, **kw):
        self.requests.append({**kw, "messages": list(kw["messages"])})      # snapshot: the list keeps growing
        stop, text = self.replies.pop(0)
        content = [SimpleNamespace(type="thinking", thinking="")] + ([SimpleNamespace(type="text", text=text)] if text else [])
        final = SimpleNamespace(stop_reason=stop, content=content, model=kw["model"],
                                usage=SimpleNamespace(input_tokens=10, output_tokens=5, cache_read_input_tokens=0,
                                                      cache_creation_input_tokens=0))

        class Stream:
            def __enter__(self):
                return SimpleNamespace(get_final_message=lambda: final)

            def __exit__(self, *exc):
                return False

        return Stream()


def test_first_turn_sends_the_prompt_verbatim_and_only_the_observation():
    c = FakeClient([("end_turn", "zoom_2d 1")])
    p = VLMPolicy(SPEC, PROMPT, client=c, model="claude-fable-5-2", effort="max")
    assert p.act(obs()).tolist() == [4, 0, 4, 4, 4, 5]
    req = c.requests[0]
    assert req["system"] == PROMPT.strip() and req["output_config"] == {"effort": "max"}
    assert not {"thinking", "tool_choice", "tools", "fallbacks", "betas"} & set(req)
    (turn,) = req["messages"]
    assert turn["role"] == "user" and [b["type"] for b in turn["content"]] == ["image", "text"]
    assert turn["content"][0]["source"] == {"type": "file", "file_id": "file_1"}
    assert "reward" not in turn["content"][1]["text"]                       # reset has no reward yet
    assert c.uploads == [("step_0000.png", "image/png", 86400)]


def test_episode_is_one_growing_conversation_of_step_outputs():
    c = FakeClient([("end_turn", "move_to 10 20"), ("end_turn", "declare")])
    p = VLMPolicy(SPEC, PROMPT, client=c)
    p.reset({"id": "main-00000"})
    p.act(obs()); p.observe(0.0, False, False)
    assert p.act(obs(z=7.0)).tolist() == [5, 0, 4, 4, 4, 4]
    msgs = c.requests[1]["messages"]
    assert [m["role"] for m in msgs] == ["user", "assistant", "user"]
    assert msgs[1]["content"][-1].text == "move_to 10 20"                   # its own reply, unchanged
    second = msgs[2]["content"][1]["text"]
    assert "position: [1.0, 2.0, 7.0]" in second and second.endswith("reward: 0\nterminated: false\ntruncated: false")
    assert "move_to" not in second and "Step" not in second                 # no summaries or hints written for it
    p.reset({"id": "main-00001"})
    assert p._messages == []


@pytest.mark.parametrize("stop,text", [("refusal", None), ("max_tokens", "move_to 1"), ("end_turn", "I am not sure.")])
def test_unusable_replies_become_a_counted_no_op(stop, text):
    p = VLMPolicy(SPEC, PROMPT, client=FakeClient([(stop, text)]))
    assert p.act(obs()).tolist() == [2, 0, 4, 4, 4, 4]       # zero zoom: the viewer does not change
    assert p.stats["invalid"] == 1 and p.stats["refusals"] == (stop == "refusal")
    assert len(p._messages) == (2 if stop == "end_turn" else 1)             # cut-off replies are not replayed


def test_oversized_frame_is_refused_before_the_api_would_resize_it():
    big = dict(obs(), image=np.zeros((2600, 5200, 3), np.uint8))
    with pytest.raises(ValueError, match="resized"):
        VLMPolicy(SPEC, PROMPT, client=FakeClient([])).act(big)


def test_needs_the_six_verb_space():
    with pytest.raises(ValueError):
        VLMPolicy(ActionSpec(verbs=5), PROMPT, client=FakeClient([]))


def test_shipped_prompt_lists_every_action_and_how_to_write_it():
    text = open(os.path.join(os.path.dirname(__file__), "..", "configs", "prompts", "search_eval.txt")).read()
    assert all(f"- {verb}" in text for verb in VERBS)
    assert "last line" in text and parse_action(text.split("for example")[1].split("`")[1]) is not None


def test_reasoning_asks_for_thinking_summaries_and_logs_them(tmp_path):
    import json
    c = FakeClient([("end_turn", "declare")])
    log = tmp_path / "steps.jsonl"
    p = VLMPolicy(SPEC, PROMPT, client=c, reasoning=True, log_path=str(log))
    p.act(obs())
    assert c.requests[0]["thinking"] == {"type": "adaptive", "display": "summarized"}
    assert "reasoning" in json.loads(log.read_text().splitlines()[0])
    c2 = FakeClient([("end_turn", "declare")])
    VLMPolicy(SPEC, PROMPT, client=c2).act(obs())
    assert "thinking" not in c2.requests[0]                 # off by default: request unchanged


def test_json_state_is_passed_on_but_task_info_never_is():
    info = {"json_state": {"position": [1.0, 2.0, 3.123456], "segments": ["720575940600000001"], "crossSectionScale": 1.0},
            "task_info": {"nearest_target_um": 7.4}}
    c = FakeClient([("end_turn", "zoom_2d 1"), ("end_turn", "declare")])
    p = VLMPolicy(SPEC, PROMPT, client=c)
    p.reset({"id": "main-00000"}, info)
    p.act(obs()); p.observe(0.0, False, False, info)
    p.act(obs())
    for req in c.requests:
        text = req["messages"][-1]["content"][1]["text"]
        assert 'json_state: {"crossSectionScale": 1.0, "position": [1.0, 2.0, 3.1235], "segments": ["720575940600000001"]}' in text
        assert "nearest_target" not in text and "task_info" not in text
    assert "json_state" not in step_text(obs(), None)               # absent when the env gives none


def test_scroll_needs_the_seven_verb_space():
    spec7 = ActionSpec(verbs=7, grid_rows=16, grid_cols=32, pane_x0=0, pane_y0=23, pane_x1=1800, pane_y1=876)
    assert parse_action("scroll 200 230 -3") == ("scroll", [200, 230, -3])
    md = to_multidiscrete("scroll", [200, 230, -3], spec7, 0.5)
    assert md[0] == 6 and md[5] == 1 and md[1] == pixel_to_cell(200, 230, spec7, 0.5)
    assert VLMPolicy(spec7, PROMPT, client=FakeClient([("end_turn", "scroll 200 230 2")])).act(obs()).tolist()[0] == 6
    p6 = VLMPolicy(SPEC, PROMPT, client=FakeClient([("end_turn", "scroll 200 230 2")]))
    assert p6.act(obs()).tolist() == [2, 0, 4, 4, 4, 4] and p6.stats["invalid"] == 1   # not available: counted no-op
