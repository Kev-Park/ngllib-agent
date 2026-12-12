"""A Claude vision model as a search-task policy: one API call per env step.

The eval loop (`evaluation.rollout`) only needs `act(obs) -> MultiDiscrete`.
Here `obs` is the RAW ngllib observation (`obs.mode: raw`): the rendered
two-pane frame plus the viewer state. Each step sends the current frame, the
viewer state and a short text history of the episode's earlier actions, and
gets back ONE action as structured output, which is mapped onto the same
6-verb MultiDiscrete space the RL policy uses -- so a VLM and a checkpoint are
scored on identical starts, actions and rewards.

    policy = VLMPolicy(spec, model="claude-opus-5-5")
    action = policy.act(obs)          # obs["image"]: H x W x 3 uint8

Credentials come from the environment (ANTHROPIC_API_KEY); nothing here reads
or stores a key. `anthropic` is imported lazily: it is not a dependency of the
training stack.
"""

from __future__ import annotations

import base64
import io
import json
import math
from collections import deque
from typing import Any

import numpy as np

from .wrappers.action import ActionSpec

# verb index in the MultiDiscrete action (wrappers/action.py)
VERBS = {"move_to": 0, "rotate_3d": 1, "zoom_3d": 2, "select": 3, "zoom_2d": 4, "declare": 5}

ACTION_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "note": {"type": "string", "description": "One short sentence: what you see and why this action."},
        "action": {"type": "string", "enum": list(VERBS)},
        "x": {"type": "integer", "description": "Image pixel column (move_to, select); 0 otherwise."},
        "y": {"type": "integer", "description": "Image pixel row (move_to, select); 0 otherwise."},
        "rx": {"type": "integer", "description": "rotate_3d: steps about the x axis, -4..4; 0 otherwise."},
        "ry": {"type": "integer", "description": "rotate_3d: steps about the y axis, -4..4; 0 otherwise."},
        "rz": {"type": "integer", "description": "rotate_3d: steps about the z axis, -4..4; 0 otherwise."},
        "amount": {"type": "integer", "description": "zoom_3d / zoom_2d: steps, -4..4 (positive zooms OUT); 0 otherwise."},
    },
    "required": ["note", "action", "x", "y", "rx", "ry", "rz", "amount"],
    "additionalProperties": False,
}

SYSTEM = """\
You are operating a Neuroglancer-style viewer of the FlyWire fruit-fly brain \
(electron microscopy with an automatic neuron segmentation). The segmentation here \
contains mistakes that human proofreaders once corrected and that have been put back, \
usually one within tens of micrometres of where you start. Each is one of:

- a false merge: two different neurons drawn as one segment (one colour continues \
across a membrane it should stop at, or a body suddenly takes on a second neuron's \
branch), or
- a false split: one neuron cut into two segments (the colour changes partway along a \
process with no membrane between the two colours).

Your job is to find one such mistake, put the 2D pane's crosshair on it, and declare it. \
A declare counts when the crosshair is within {eps_um:g} micrometre of the mistake; the \
episode then ends in success. A declare anywhere else costs a small penalty and the \
episode continues, so declare when you have a specific reason, not to probe. You have \
a limited number of steps.

THE IMAGE ({width}x{height} px, origin top-left, x right, y down)
- Left half (x < {half}): the 2D pane. One electron-microscopy section, every segment \
tinted its own colour. The red/green crosshair at its centre marks your current \
position; this is the point a declare refers to.
- Right half (x >= {half}): the 3D pane. Meshes of the segments you have selected, with \
the current section drawn as a plane through them. Empty until you select something.
- The thin strip at the very top is a toolbar; do not click it.

ACTIONS (exactly one per step)
- move_to x y: jump the view to that point. In the 2D pane this recentres the section \
on the pixel. In the 3D pane it jumps to the mesh surface under the pixel, which is how \
you move ALONG a neuron and change depth (sections are stacked along z).
- select x y: toggle the segment under the pixel (2D or 3D pane). A selected segment \
gets its mesh drawn in the 3D pane; selecting it again hides it.
- rotate_3d rx ry rz: turn the 3D camera, each in -4..4 steps of about 4.6 degrees. \
The 2D pane does not change.
- zoom_3d amount: -4..4 steps; positive zooms the 3D pane out, negative in.
- zoom_2d amount: -4..4 steps; positive widens the 2D pane's field of view, negative \
narrows it.
- declare: state that the mistake is at the 2D crosshair.

Give pixel coordinates as absolute pixels of the image you are shown. Fill every field; \
use 0 for the ones your action does not use. Keep `note` to one short sentence.

After a move the panes may take a step or two to finish loading; if a pane looks \
unchanged or half-drawn right after a move, a small harmless action (for example \
zoom_3d with amount 0) lets it catch up."""

# Image limits for coordinate-exact input (no server-side resize): Claude 4.7+
HIGH_RES = (2576, 4784)   # max long edge px, max visual tokens (28 px each)


def _fits(width: int, height: int, max_edge: int = HIGH_RES[0], max_tokens: int = HIGH_RES[1]) -> bool:
    return (math.ceil(width / 28) * 28 <= max_edge and math.ceil(height / 28) * 28 <= max_edge
            and math.ceil(width / 28) * math.ceil(height / 28) <= max_tokens)


def pixel_to_cell(x: float, y: float, spec: ActionSpec, capture_scale: float) -> int:
    """Image pixel -> the click-grid cell containing it (clipped to the grid)."""
    cx, cy = x / capture_scale, y / capture_scale          # image px -> CSS px
    col = int((cx - spec.pane_x0) / ((spec.pane_x1 - spec.pane_x0) / spec.grid_cols))
    row = int((cy - spec.pane_y0) / ((spec.pane_y1 - spec.pane_y0) / spec.grid_rows))
    col, row = min(max(col, 0), spec.grid_cols - 1), min(max(row, 0), spec.grid_rows - 1)
    return row * spec.grid_cols + col


def to_multidiscrete(a: dict[str, Any], spec: ActionSpec, capture_scale: float) -> np.ndarray:
    """A parsed model action -> [verb, cell, rx, ry, rz, zoom] (unused slots neutral)."""
    def signed(v, bins):          # -k..k steps -> bin index, clamped
        half = bins // 2
        return int(min(max(int(v), -half), half)) + half

    verb = VERBS[a["action"]]
    r, z = spec.rotation_bins_per_axis, spec.zoom_bins
    out = [verb, 0, r // 2, r // 2, r // 2, z // 2]
    if a["action"] in ("move_to", "select"):
        out[1] = pixel_to_cell(a["x"], a["y"], spec, capture_scale)
    elif a["action"] == "rotate_3d":
        out[2:5] = [signed(a["rx"], r), signed(a["ry"], r), signed(a["rz"], r)]
    elif a["action"] in ("zoom_3d", "zoom_2d"):
        out[5] = signed(a["amount"], z)
    return np.asarray(out, dtype=np.int64)


def describe(a: dict[str, Any]) -> str:
    kind = a["action"]
    if kind in ("move_to", "select"):
        return f"{kind} ({a['x']}, {a['y']})"
    if kind == "rotate_3d":
        return f"rotate_3d ({a['rx']}, {a['ry']}, {a['rz']})"
    if kind in ("zoom_3d", "zoom_2d"):
        return f"{kind} {a['amount']}"
    return "declare"


class VLMPolicy:
    """`act(obs)` backed by the Claude Messages API (stateless calls; the episode's
    memory is a text history of its own last `history` actions).

    `fallback`: on a safety refusal, let the API re-run the step on its default
    fallback model. Each step's serving model is recorded (`stats["served_by"]`),
    so a benchmark can tell how many steps the named model did not answer.
    """

    NOOP = {"note": "", "action": "zoom_3d", "x": 0, "y": 0, "rx": 0, "ry": 0, "rz": 0, "amount": 0}
    FALLBACK_BETA = "server-side-fallback-2026-07-01"

    def __init__(self, spec: ActionSpec, *, model: str = "claude-opus-5-5", effort: str = "medium",
                 capture_scale: float = 0.5, eps_um: float = 1.0, history: int = 12,
                 fallback: bool = True, max_tokens: int = 64000, log_path: str | None = None,
                 client: Any = None):
        if spec.verbs != 6:
            raise ValueError("VLMPolicy drives the 6-verb search action space (action.verbs: 6)")
        if spec.split_click_heads:
            raise ValueError("VLMPolicy expects one shared click cell (split_click_heads: false)")
        if client is None:
            import anthropic   # optional dependency: only VLM evals need it

            # a high-effort step can think for minutes: long timeout, streamed replies
            client = anthropic.Anthropic(max_retries=5, timeout=1800.0)
        self.client, self.spec, self.model, self.effort = client, spec, model, effort
        self.capture_scale, self.eps_um, self.fallback = capture_scale, eps_um, fallback
        self.max_tokens = max_tokens
        self._history: deque[str] = deque(maxlen=history)
        self._system: str | None = None
        self._step = 0
        self._episode: str | None = None
        self._log = open(log_path, "a") if log_path else None
        self.stats: dict[str, Any] = {"calls": 0, "invalid": 0, "refusals": 0, "input_tokens": 0,
                                      "output_tokens": 0, "cache_read_input_tokens": 0, "served_by": {}}

    # -- episode bookkeeping (evaluation.rollout calls reset() per start) -------

    def reset(self, start: dict[str, Any] | None = None) -> None:
        self._history.clear()
        self._step = 0
        self._episode = str(start["id"]) if start else None

    # -- request ---------------------------------------------------------------

    def _image_block(self, image: np.ndarray) -> dict[str, Any]:
        from PIL import Image

        h, w = image.shape[:2]
        if not _fits(w, h):
            raise ValueError(f"frame {w}x{h} would be resized by the API; lower env.capture_scale")
        buf = io.BytesIO()
        Image.fromarray(np.ascontiguousarray(image[..., :3])).save(buf, format="PNG")
        return {"type": "image", "source": {"type": "base64", "media_type": "image/png",
                                           "data": base64.standard_b64encode(buf.getvalue()).decode("ascii")}}

    def _user_text(self, obs: dict[str, Any]) -> str:
        pos = np.asarray(obs["position"], float).round().astype(int).tolist()
        lines = [f"Step {self._step + 1}.",
                 f"Position (voxels of 4x4x40 nm): x={pos[0]} y={pos[1]} z={pos[2]}. "
                 f"2D zoom (cross-section scale): {float(np.ravel(obs['xs_scale'])[0]):.2f}. "
                 f"3D zoom (projection scale): {float(np.ravel(obs['proj_scale'])[0]):.0f}."]
        if self._history:
            lines.append("Your earlier actions this episode, oldest first:")
            lines += [f"  {h}" for h in self._history]
        lines.append("Choose the next action.")
        return "\n".join(lines)

    def _request(self, obs: dict[str, Any]):
        image = np.asarray(obs["image"])
        if self._system is None:
            h, w = image.shape[:2]
            self._system = SYSTEM.format(eps_um=self.eps_um, width=w, height=h, half=w // 2)
        kwargs: dict[str, Any] = dict(
            model=self.model, max_tokens=self.max_tokens,
            # frozen system prompt first: the only part shared by every step (it caches
            # only if it reaches the model's minimum cacheable length)
            system=[{"type": "text", "text": self._system, "cache_control": {"type": "ephemeral"}}],
            output_config={"effort": self.effort, "format": {"type": "json_schema", "schema": ACTION_SCHEMA}},
            messages=[{"role": "user", "content": [self._image_block(image),
                                                   {"type": "text", "text": self._user_text(obs)}]}],
        )
        # streamed: max_tokens is sized for max-effort thinking, which would time out unstreamed
        stream = (self.client.beta.messages.stream(betas=[self.FALLBACK_BETA], fallbacks="default", **kwargs)
                  if self.fallback else self.client.messages.stream(**kwargs))
        with stream as s:
            return s.get_final_message()

    # -- policy ------------------------------------------------------------------

    def act(self, obs: dict[str, Any]) -> np.ndarray:
        if self._history and self._history[-1].endswith("declare"):
            # the episode went on, so that declare was not within range of a mistake
            self._history[-1] += " -> no mistake within range there"
        response = self._request(obs)
        st = self.stats
        st["calls"] += 1
        for k in ("input_tokens", "output_tokens", "cache_read_input_tokens"):
            st[k] += int(getattr(response.usage, k, 0) or 0)
        st["served_by"][response.model] = st["served_by"].get(response.model, 0) + 1

        action, problem = None, None
        if response.stop_reason == "refusal":
            st["refusals"] += 1
            problem = "refusal"
        elif response.stop_reason == "max_tokens":
            problem = "max_tokens"
        else:
            text = next((b.text for b in response.content if b.type == "text"), None)
            try:
                action = json.loads(text) if text else None
                if action is None or action.get("action") not in VERBS:
                    action, problem = None, "no_action"
            except (json.JSONDecodeError, AttributeError):
                problem = "bad_json"
        if action is None:        # the step still has to happen: a zero zoom changes nothing
            st["invalid"] += 1
            action = dict(self.NOOP, note=f"({problem})")

        md = to_multidiscrete(action, self.spec, self.capture_scale)
        self._step += 1
        self._history.append(f"{self._step}: {describe(action)}")
        if self._log:
            self._log.write(json.dumps({"episode": self._episode, "step": self._step, "action": action,
                                        "md": md.tolist(), "model": response.model, "problem": problem,
                                        "stop_reason": response.stop_reason}) + "\n")
            self._log.flush()
        return md

    def close(self) -> None:
        if self._log:
            self._log.close()
