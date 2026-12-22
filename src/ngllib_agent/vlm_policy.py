"""A Claude vision model as a search-task policy: a plain agent loop over env.step.

Strict no-help protocol. The model gets exactly two things:

  * the system prompt: the caller's text, verbatim (it describes the task, the
    actions and how to write them -- configs/prompts/search_eval.txt);
  * one user turn per env step holding that step's outputs and nothing else:
    the observation (the rendered frame and the viewer-state arrays), the
    viewer's JSON state, the reward and the terminated / truncated flags.

The episode is one growing conversation, so the model's memory is its own
earlier replies and the earlier step outputs -- no summaries or hints are
written for it. Its reply is free text; the action is read from the last line
and mapped onto the 6-verb MultiDiscrete space the RL policy uses, so a VLM
and a checkpoint are scored on identical starts, actions and rewards.

Of `info`, only `json_state` (the viewer's Neuroglancer state, which adds the
selected segments) is passed on: `info["task_info"]` carries the distance to
the nearest error, which is the answer.

    policy = VLMPolicy(spec, prompt_text, model="claude-fable-5-2", effort="max")
    policy.reset(start); action = policy.act(obs); policy.observe(reward, terminated, truncated)

Credentials come from the environment (ANTHROPIC_API_KEY); nothing here reads
or stores a key. `anthropic` is imported lazily: it is not a dependency of the
training stack.
"""

from __future__ import annotations

import io
import json
import math
import os
import re
from typing import Any

import numpy as np

from .wrappers.action import ActionSpec

# action name -> (verb index in the MultiDiscrete action, number of integer arguments)
VERBS = {"move_to": (0, 2), "rotate_3d": (1, 3), "zoom_3d": (2, 1), "select": (3, 2),
         "zoom_2d": (4, 1), "declare": (5, 0), "scroll": (6, 3)}      # scroll needs action.verbs: 7

# Image limits for coordinate-exact input (no server-side resize): Claude 4.7+
HIGH_RES = (2576, 4784)   # max long edge px, max visual tokens (28 px each)


def _fits(width: int, height: int, max_edge: int = HIGH_RES[0], max_tokens: int = HIGH_RES[1]) -> bool:
    return (math.ceil(width / 28) * 28 <= max_edge and math.ceil(height / 28) * 28 <= max_edge
            and math.ceil(width / 28) * math.ceil(height / 28) <= max_tokens)


def parse_action(text: str) -> tuple[str, list[int]] | None:
    """The action on the reply's last non-empty line, or None if that line is not one.

    Only the last line counts (the prompt asks for it there), so an action
    merely mentioned while reasoning is never executed. Markdown and
    punctuation around the words are ignored: `move_to(412, 230)` parses.
    """
    lines = [ln for ln in text.splitlines() if ln.strip()]
    if not lines:
        return None
    tokens = re.sub(r"[`*(),\[\]:=]", " ", lines[-1]).split()
    for i, tok in enumerate(tokens):
        if tok in VERBS:
            n = VERBS[tok][1]
            args = tokens[i + 1:i + 1 + n]
            if len(args) == n and all(re.fullmatch(r"-?\d+", a) for a in args):
                return tok, [int(a) for a in args]
            return None
    return None


def pixel_to_cell(x: float, y: float, spec: ActionSpec, capture_scale: float) -> int:
    """Image pixel -> the click-grid cell containing it (clipped to the grid)."""
    cx, cy = x / capture_scale, y / capture_scale          # image px -> CSS px
    col = int((cx - spec.pane_x0) / ((spec.pane_x1 - spec.pane_x0) / spec.grid_cols))
    row = int((cy - spec.pane_y0) / ((spec.pane_y1 - spec.pane_y0) / spec.grid_rows))
    col, row = min(max(col, 0), spec.grid_cols - 1), min(max(row, 0), spec.grid_rows - 1)
    return row * spec.grid_cols + col


def to_multidiscrete(name: str, args: list[int], spec: ActionSpec, capture_scale: float) -> np.ndarray:
    """A parsed action -> [verb, cell, rx, ry, rz, zoom] (unused slots neutral)."""
    def signed(v, bins):          # -k..k steps -> bin index, clamped
        half = bins // 2
        return int(min(max(int(v), -half), half)) + half

    r, z = spec.rotation_bins_per_axis, spec.zoom_bins
    out = [VERBS[name][0], 0, r // 2, r // 2, r // 2, z // 2]
    if name in ("move_to", "select"):
        out[1] = pixel_to_cell(args[0], args[1], spec, capture_scale)
    elif name == "rotate_3d":
        out[2:5] = [signed(a, r) for a in args]
    elif name in ("zoom_3d", "zoom_2d"):
        out[5] = signed(args[0], z)
    elif name == "scroll":          # wheel over the pane under (x, y); notches share the zoom slot
        out[1] = pixel_to_cell(args[0], args[1], spec, capture_scale)
        out[5] = signed(args[2], z)
    return np.asarray(out, dtype=np.int64)


def step_text(obs: dict[str, Any], outcome: tuple[float, bool, bool] | None,
              json_state: dict[str, Any] | None = None) -> str:
    """The env.step outputs as text (the image is attached beside it). After
    reset there is no reward or flag yet, so only the observation is listed."""
    def arr(v):
        return json.dumps(np.round(np.asarray(v, float).ravel(), 4).tolist())

    lines = ["observation:", "  image: (attached)"]
    lines += [f"  {k}: {arr(obs[k])}" for k in ("position", "xs_scale", "orientation", "proj_scale") if k in obs]
    if json_state is not None:      # the viewer's own state (info["json_state"]): adds the selected segments
        lines.append("json_state: " + json.dumps(_rounded(json_state), sort_keys=True))
    if outcome is not None:
        reward, terminated, truncated = outcome
        lines += [f"reward: {reward:g}", f"terminated: {str(bool(terminated)).lower()}",
                  f"truncated: {str(bool(truncated)).lower()}"]
    return "\n".join(lines)


def _rounded(value):
    """Floats to 4 decimals, recursively, so the state stays readable."""
    if isinstance(value, dict):
        return {k: _rounded(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_rounded(v) for v in value]
    return round(value, 4) if isinstance(value, float) else value


class VLMPolicy:
    """`act(obs)` backed by the Claude Messages API, one conversation per episode.

    Frames go through the Files API (uploaded once, referenced by id), so the
    growing history is not re-uploaded as base64 on every step; they expire
    after `file_ttl_s`. A reply with no readable action still costs a step: a
    zero zoom, which changes nothing in the viewer.
    """

    NOOP = ("zoom_3d", [0])

    def __init__(self, spec: ActionSpec, prompt: str, *, model: str = "claude-opus-5-5", effort: str = "medium",
                 capture_scale: float = 0.5, max_tokens: int = 64000, file_ttl_s: int = 86400,
                 log_path: str | None = None, frame_dir: str | None = None, reasoning: bool = False,
                 client: Any = None):
        if spec.verbs not in (6, 7):
            raise ValueError("VLMPolicy drives the search action space (action.verbs: 6, or 7 with scroll)")
        if spec.split_click_heads:
            raise ValueError("VLMPolicy expects one shared click cell (split_click_heads: false)")
        if client is None:
            import anthropic   # optional dependency: only VLM evals need it

            # a high-effort step can think for minutes: long timeout, streamed replies
            client = anthropic.Anthropic(max_retries=5, timeout=1800.0)
        self.client, self.spec, self.model, self.effort = client, spec, model, effort
        self.capture_scale, self.max_tokens, self.file_ttl_s = capture_scale, max_tokens, file_ttl_s
        self._system = prompt.strip()       # sent verbatim
        self._messages: list[dict[str, Any]] = []
        self._outcome: tuple[float, bool, bool] | None = None
        self._json_state: dict[str, Any] | None = None
        self._step = 0
        self._episode: str | None = None
        self._log = open(log_path, "a") if log_path else None
        self._frame_dir = frame_dir        # keep what the model saw, next to its replies
        # reasoning: ask the API for a readable SUMMARY of the model's thinking and log it per step.
        # Thinking happens either way; this only makes it visible, the prompt is untouched.
        self._reasoning = reasoning
        if frame_dir:
            os.makedirs(frame_dir, exist_ok=True)
        self.stats: dict[str, Any] = {"calls": 0, "invalid": 0, "refusals": 0, "input_tokens": 0,
                                      "output_tokens": 0, "cache_read_input_tokens": 0,
                                      "cache_creation_input_tokens": 0}

    # -- episode bookkeeping (evaluation.rollout calls these) ------------------

    def reset(self, start: dict[str, Any] | None = None, info: dict[str, Any] | None = None) -> None:
        self._messages, self._outcome, self._step = [], None, 0
        self._json_state = (info or {}).get("json_state")
        self._episode = str(start["id"]) if start else None

    def observe(self, reward: float, terminated: bool, truncated: bool, info: dict[str, Any] | None = None) -> None:
        """The rest of env.step's outputs, for the next user turn."""
        self._outcome = (float(reward), bool(terminated), bool(truncated))
        # ONLY the viewer state from info: info["task_info"] holds the distance to the nearest error
        self._json_state = (info or {}).get("json_state")

    # -- request ---------------------------------------------------------------

    def _image_block(self, image: np.ndarray) -> dict[str, Any]:
        from PIL import Image

        h, w = image.shape[:2]
        if not _fits(w, h):
            raise ValueError(f"frame {w}x{h} would be resized by the API; lower env.capture_scale")
        buf = io.BytesIO()
        Image.fromarray(np.ascontiguousarray(image[..., :3])).save(buf, format="PNG")
        if self._frame_dir:
            with open(os.path.join(self._frame_dir, f"{self._episode or 'episode'}_{self._step:04d}.png"), "wb") as f:
                f.write(buf.getvalue())
        uploaded = self.client.files.upload(file=(f"step_{self._step:04d}.png", buf.getvalue(), "image/png"),
                                            expires_in_seconds=self.file_ttl_s)
        return {"type": "image", "source": {"type": "file", "file_id": uploaded.id}}

    def _request(self):
        # streamed: max_tokens is sized for max-effort thinking, which would time out unstreamed.
        # Top-level cache_control caches the conversation so far; each step re-reads it.
        with self.client.messages.stream(
                model=self.model, max_tokens=self.max_tokens, system=self._system,
                output_config={"effort": self.effort}, cache_control={"type": "ephemeral"},
                **({"thinking": {"type": "adaptive", "display": "summarized"}} if self._reasoning else {}),
                messages=self._messages) as stream:
            return stream.get_final_message()

    # -- policy ------------------------------------------------------------------

    def act(self, obs: dict[str, Any]) -> np.ndarray:
        self._messages.append({"role": "user", "content": [
            self._image_block(np.asarray(obs["image"])),
            {"type": "text", "text": step_text(obs, self._outcome, self._json_state)}]})
        response = self._request()
        st = self.stats
        st["calls"] += 1
        for k in ("input_tokens", "output_tokens", "cache_read_input_tokens", "cache_creation_input_tokens"):
            st[k] += int(getattr(response.usage, k, 0) or 0)

        text = "\n".join(b.text for b in response.content if b.type == "text")
        action, problem = None, None
        if response.stop_reason == "refusal":
            st["refusals"] += 1
            problem = "refusal"
        elif response.stop_reason == "max_tokens":
            problem = "max_tokens"
        else:
            # the reply joins the conversation unchanged (thinking blocks included)
            self._messages.append({"role": "assistant", "content": response.content})
            action = parse_action(text)
            if action is not None and VERBS[action[0]][0] >= self.spec.verbs:
                action = None                     # a verb this action space does not have
            if action is None:
                problem = "no_action"
        if action is None:
            st["invalid"] += 1
            action = self.NOOP

        md = to_multidiscrete(*action, self.spec, self.capture_scale)
        self._step += 1
        if self._log:
            self._log.write(json.dumps({"episode": self._episode, "step": self._step, "action": list(action),
                                        "md": md.tolist(), "problem": problem, "model": response.model,
                                        "stop_reason": response.stop_reason, "reply": text[-4000:],
                                        "segments": (self._json_state or {}).get("segments"),   # selected when it acted
                                        "reasoning": " ".join(getattr(b, "thinking", "") or "" for b in response.content
                                                              if b.type == "thinking").strip()[-12000:],
                                        "output_tokens": int(getattr(response.usage, "output_tokens", 0) or 0)}) + "\n")
            self._log.flush()
        return md

    def close(self) -> None:
        if self._log:
            self._log.close()
