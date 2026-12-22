"""MultiDiscrete -> ngllib 0.2 Dict action translation (agent_plan.md §10).

Policy-facing action: `MultiDiscrete([4, num_cells, R, R, R, Z])` — four mutually
exclusive verbs (right_click / rotate / zoom / double_click). Decoded into
ngllib's Dict action space. Targets an **euler-orientation** `Environment` so the
three rotate bins map onto `delta_orient` (length 3); quaternion mode is rejected.

Extends the legacy `action_translator.py` (which had only click+rotate) with the
zoom verb via `delta_proj_scale` and double-click (NG `select`, bound to
dblclick0) via `_NGL_DOUBLE_CLICK`.

The click grid spans the WHOLE window, both panes, not just the 3D pane: NG
accepts move-to-mouse-position and select on either, and the simulator now
matches Chrome on both. Cell size is unchanged from the 3D-pane-only grid
(28.125 px) — the column count doubles with the width.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

# ngllib Dict `action_type` codes (from Environment._build_action_space):
#   0=left_click, 1=right_click, 2=double_click, 3=edit_state
_NGL_RIGHT_CLICK = 1
_NGL_DOUBLE_CLICK = 2
_NGL_EDIT_STATE = 3
_NGL_WHEEL_UP = 4      # +1 slice along the pane's view axis (z+1 in the 2D pane)
_NGL_WHEEL_DOWN = 5


@dataclass(frozen=True)
class ActionSpec:
    # 7 adds scroll (mouse wheel: steps the view slice by slice; ngllib wheel_up/wheel_down).
    # 3 = right_click / rotate / zoom (every checkpoint before 2026-09-10);
    # 4 adds double_click; 5 adds xs_zoom, the 2D pane's own zoom; 6 adds
    # declare (search task: an error is at the crosshair; no arguments). Part of the
    # spec because it sizes the policy head: a 3-verb checkpoint cannot be
    # loaded into a 4-verb module. Configs say which they are (action.verbs);
    # the default is the current action space.
    #
    # xs_zoom is a VERB rather than a second zoom axis on verb 2: the verbs are
    # already mutually exclusive modes, so a new axis would add an nvec
    # dimension every other verb has to learn to ignore, while a verb reuses
    # the existing zoom bin and only widens the verb head.
    verbs: int = 4
    grid_rows: int = 32
    grid_cols: int = 64
    pane_x0: float = 0.0
    pane_y0: float = 0.0
    pane_x1: float = 1800.0
    pane_y1: float = 900.0
    rotation_bins_per_axis: int = 9
    rotation_step_rad: float = 0.08
    zoom_bins: int = 9
    zoom_step: float = 500.0
    # crossSectionScale is canonical voxels per CSS px (~2.03 on the calibrated
    # FlyWire start state), so its steps are small in absolute terms where the
    # 3D zoom's are hundreds. 0.25 per bin gives +/-1.0 over four bins from
    # centre -- roughly a halving/doubling of the 2D field of view.
    xs_zoom_step: float = 0.25
    # Separate click-cell distributions for right_click and double_click
    # (2026-10-05, v7f). Each spans the SAME full grid over both panes -- the
    # split is by verb, not by pane, since both verbs act on both panes. With
    # one shared cell head, sharpening it toward right-click targets pulled
    # mass off double-click targets and the policy hopped less (head-entropy
    # probe: 91 -> 18 effective cells went with P(dblclick) 5.1% -> 1.9%).
    split_click_heads: bool = False

    @property
    def num_cells(self) -> int:
        return self.grid_rows * self.grid_cols

    def __post_init__(self) -> None:
        if self.verbs not in (3, 4, 5, 6, 7):
            raise ValueError(f"verbs must be 3-7; got {self.verbs}")
        if self.split_click_heads and self.verbs < 4:
            raise ValueError("split_click_heads needs the double_click verb (verbs >= 4)")

    def nvec(self) -> list[int]:
        # [action_type, click_cell, rot_x, rot_y, rot_z, zoom], or with split
        # heads [action_type, right_click_cell, double_click_cell, rot..., zoom]
        r = self.rotation_bins_per_axis
        cells = [self.num_cells, self.num_cells] if self.split_click_heads else [self.num_cells]
        return [self.verbs, *cells, r, r, r, self.zoom_bins]

    def click_cell(self, md_action) -> int:
        """The grid cell the sampled verb uses (right_click -> index 1;
        double_click -> index 2 with split heads, else the shared index 1)."""
        a = [int(v) for v in md_action]
        return a[2] if (self.split_click_heads and a[0] == 3) else a[1]


def _bin_to_signed(bin_index: int, bins_per_axis: int, step: float) -> float:
    """Center bin (bins//2) = 0; symmetric signed magnitude in `step` units."""
    return (bin_index - bins_per_axis // 2) * step


def cell_to_pixel(cell: int, spec: ActionSpec) -> tuple[float, float]:
    """Grid cell index -> pixel (x, y) at the cell center, over both panes."""
    row = cell // spec.grid_cols
    col = cell % spec.grid_cols
    cell_w = (spec.pane_x1 - spec.pane_x0) / spec.grid_cols
    cell_h = (spec.pane_y1 - spec.pane_y0) / spec.grid_rows
    x = spec.pane_x0 + (col + 0.5) * cell_w
    y = spec.pane_y0 + (row + 0.5) * cell_h
    return float(x), float(y)


def decode(md_action, spec: ActionSpec, orient_dim: int = 3) -> dict[str, Any]:
    """Translate a MultiDiscrete sample into an ngllib Dict action.

    Verbs are mutually exclusive; unused fields stay at their neutral zero.
    """
    vals = [int(v) for v in md_action]
    a_type = vals[0]
    cell = spec.click_cell(vals)
    dx, dy, dz, dzoom = vals[-4:]
    act: dict[str, Any] = {
        "action_type": 0,
        "mouse_xy": np.zeros(2, dtype=np.float32),
        "modifiers": np.zeros(3, dtype=np.int8),
        "delta_pos": np.zeros(3, dtype=np.float32),
        "delta_xs_scale": np.zeros(1, dtype=np.float32),
        "delta_orient": np.zeros(orient_dim, dtype=np.float32),
        "delta_proj_scale": np.zeros(1, dtype=np.float32),
    }

    if a_type == 0:  # right_click: move-to-mouse-position
        act["action_type"] = _NGL_RIGHT_CLICK
        x, y = cell_to_pixel(cell, spec)
        act["mouse_xy"] = np.array([x, y], dtype=np.float32)
    elif a_type == 1:  # rotate (euler deltas)
        act["action_type"] = _NGL_EDIT_STATE
        r, s = spec.rotation_bins_per_axis, spec.rotation_step_rad
        act["delta_orient"][:3] = (
            _bin_to_signed(dx, r, s),
            _bin_to_signed(dy, r, s),
            _bin_to_signed(dz, r, s),
        )
    elif a_type == 2:  # zoom (projection scale delta)
        act["action_type"] = _NGL_EDIT_STATE
        act["delta_proj_scale"][0] = _bin_to_signed(dzoom, spec.zoom_bins, spec.zoom_step)
    elif a_type == 4 and spec.verbs >= 5:  # xs_zoom: the 2D pane's own zoom
        act["action_type"] = _NGL_EDIT_STATE
        act["delta_xs_scale"][0] = _bin_to_signed(dzoom, spec.zoom_bins, spec.xs_zoom_step)
    elif a_type == 6 and spec.verbs == 7:  # scroll: mouse wheel over the pane under the cell
        # ngllib's wheel action has no magnitude (Neuroglancer reads only the wheel's sign):
        # the signed bin gives the direction, and its size a repeat count the wrapper
        # delivers as that many wheel actions in one policy step.
        notches = int(_bin_to_signed(dzoom, spec.zoom_bins, 1))
        if notches:
            act["action_type"] = _NGL_WHEEL_UP if notches > 0 else _NGL_WHEEL_DOWN
            x, y = cell_to_pixel(cell, spec)
            act["mouse_xy"] = np.array([x, y], dtype=np.float32)
            act["wheel_repeat"] = abs(notches)
        else:                       # zero notches: nothing happens
            act["action_type"] = _NGL_EDIT_STATE
    elif a_type == 5 and spec.verbs >= 6:  # declare: "there is an error at the crosshair"
        # No viewer change (a zero state edit); the flag rides on the Dict action
        # to the task's reward/termination factories (search task, 2026-12-07).
        act["action_type"] = _NGL_EDIT_STATE
        act["declare"] = 1
    elif a_type == 3 and spec.verbs >= 4:  # double_click: NG `select` toggles the segment
        act["action_type"] = _NGL_DOUBLE_CLICK
        x, y = cell_to_pixel(cell, spec)
        act["mouse_xy"] = np.array([x, y], dtype=np.float32)
    else:  # pragma: no cover - MultiDiscrete can't emit this
        raise ValueError(f"action_type out of range: {a_type}")

    return act


class MultiDiscreteActionWrapper:
    """gymnasium `ActionWrapper` exposing `MultiDiscrete` to the policy and
    decoding to ngllib's Dict action on `step`. Imported lazily to keep the
    decode logic free of a gymnasium dependency for unit tests."""

    def __new__(cls, env, spec: ActionSpec | None = None):
        import gymnasium as gym
        from gymnasium import spaces

        spec = spec or ActionSpec()
        orientation = getattr(env.unwrapped, "orientation", "euler")
        if orientation != "euler":
            raise ValueError(
                "MultiDiscreteActionWrapper requires an euler-orientation Environment "
                f"(delta_orient dim 3); got orientation={orientation!r}"
            )

        class _Impl(gym.ActionWrapper):
            def __init__(self, env, spec):
                super().__init__(env)
                self._action_spec = spec  # not `spec`: collides with Wrapper.spec (EnvSpec)
                self.action_space = spaces.MultiDiscrete(spec.nvec())

            def action(self, action):
                return decode(action, self._action_spec, orient_dim=3)

            def step(self, action):
                act = self.action(action)
                repeat = int(act.pop("wheel_repeat", 1))
                total = 0.0
                for _ in range(repeat):      # a scroll of n notches = n wheel actions, one policy step
                    obs, reward, terminated, truncated, info = self.env.step(act)
                    total += float(reward)
                    if terminated or truncated:
                        break
                return obs, total, terminated, truncated, info

        return _Impl(env, spec)
