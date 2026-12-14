"""Guarded click execution for the Ubuntu GNOME Xorg desktop.

The inference service returns normalized click coordinates. This module maps
them to the current display and injects a left click only while the window
captured for the request is still active. It intentionally supports no shell,
keyboard, or arbitrary command actions.
"""

from __future__ import annotations

import math
import os
import subprocess
import time
from dataclasses import dataclass
from typing import Any, Callable, Mapping


class DesktopActionError(RuntimeError):
    """An action could not be safely planned or issued."""


@dataclass(frozen=True)
class WindowIdentity:
    window_id: str
    title: str


@dataclass(frozen=True)
class ClickPlan:
    x: int
    y: int
    screen_size: tuple[int, int]
    window: WindowIdentity


@dataclass(frozen=True)
class ClickResult:
    x: int
    y: int
    screen_size: tuple[int, int]
    window: WindowIdentity
    acknowledged: bool
    duration_ms: float


Runner = Callable[..., subprocess.CompletedProcess[str]]


class GnomeActionExecutor:
    """Plan and issue normalized left clicks through GNOME's Xorg session."""

    def __init__(self, runner: Runner = subprocess.run, environ: Mapping[str, str] | None = None):
        self._run = runner
        self._environ = os.environ if environ is None else environ

    def _require_xorg(self) -> None:
        session_type = self._environ.get("XDG_SESSION_TYPE", "").casefold()
        display = self._environ.get("DISPLAY", "")
        if session_type != "x11" or not display:
            raise DesktopActionError(
                "click injection requires an active GNOME Xorg session (XDG_SESSION_TYPE=x11 and DISPLAY set)"
            )

    def screen_size(self) -> tuple[int, int]:
        self._require_xorg()
        try:
            completed = self._run(
                ["xdotool", "getdisplaygeometry"], check=True, capture_output=True,
                text=True, timeout=3,
            )
            width, height = (int(part) for part in completed.stdout.split())
        except (OSError, subprocess.SubprocessError, ValueError) as exc:
            raise DesktopActionError(f"unable to read X11 display geometry: {exc}") from exc
        if width <= 0 or height <= 0:
            raise DesktopActionError(f"invalid X11 display geometry: {(width, height)!r}")
        return width, height

    @property
    def display(self) -> str:
        """Return the display belonging to the guarded Xorg session."""
        self._require_xorg()
        return self._environ["DISPLAY"]

    def capture_window_identity(self) -> WindowIdentity:
        self._require_xorg()
        try:
            active = self._run(
                ["xdotool", "getactivewindow"], check=True, capture_output=True,
                text=True, timeout=3,
            ).stdout.strip()
            if not active or any(char.isspace() for char in active):
                raise ValueError("active window ID is empty or malformed")
            title = self._run(
                ["xdotool", "getwindowname", active], check=True, capture_output=True,
                text=True, timeout=3,
            ).stdout.rstrip("\r\n")
        except (OSError, subprocess.SubprocessError, ValueError) as exc:
            raise DesktopActionError(f"unable to identify the active X11 window: {exc}") from exc
        if not title:
            raise DesktopActionError("active X11 window has no title; refusing to click")
        return WindowIdentity(active, title)

    @staticmethod
    def _normalized_coordinate(value: Any, name: str) -> float:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise DesktopActionError(f"action {name} must be a finite normalized number")
        if not 0.0 <= value < 1.0:
            raise DesktopActionError(f"action {name} must be finite and in [0, 1), got {value!r}")
        return float(value)

    def plan_click(
        self,
        action: Mapping[str, Any],
        *,
        expected_window: WindowIdentity | None = None,
        expected_screen_size: tuple[int, int] | None = None,
        allowed_box: tuple[int, int, int, int] | list[int] | None = None,
    ) -> ClickPlan:
        """Validate an action and calculate its pixel point without input injection."""
        if not isinstance(action, Mapping):
            raise DesktopActionError("action must be an object")
        if action.get("type") != "click":
            raise DesktopActionError(f"unsupported action type: {action.get('type')!r}")
        unexpected = set(action) - {"type", "x", "y"}
        missing = {"type", "x", "y"} - set(action)
        if unexpected or missing:
            raise DesktopActionError(
                f"click action fields are invalid (missing={sorted(missing)}, unexpected={sorted(unexpected)})"
            )
        width, height = self.screen_size()
        size = (width, height)
        if expected_screen_size is not None and size != expected_screen_size:
            raise DesktopActionError(
                f"display geometry changed: captured {expected_screen_size!r}, current {size!r}"
            )
        window = self.capture_window_identity()
        if expected_window is not None and window != expected_window:
            raise DesktopActionError(
                f"active window changed: captured {expected_window!r}, current {window!r}"
            )
        nx = self._normalized_coordinate(action.get("x"), "x")
        ny = self._normalized_coordinate(action.get("y"), "y")
        x, y = math.floor(nx * width), math.floor(ny * height)
        if allowed_box is not None:
            if (len(allowed_box) != 4 or any(isinstance(v, bool) or not isinstance(v, int) for v in allowed_box)
                    or not (0 <= allowed_box[0] < allowed_box[2] <= width
                            and 0 <= allowed_box[1] < allowed_box[3] <= height)):
                raise DesktopActionError(f"invalid allowed click box: {allowed_box!r}")
            x0, y0, x1, y1 = allowed_box
            if not (x0 <= x < x1 and y0 <= y < y1):
                raise DesktopActionError(
                    f"predicted click ({x}, {y}) falls outside accepted target box {allowed_box!r}"
                )
        return ClickPlan(x, y, size, window)

    def click(
        self,
        action: Mapping[str, Any],
        *,
        expected_window: WindowIdentity | None = None,
        expected_screen_size: tuple[int, int] | None = None,
        allowed_box: tuple[int, int, int, int] | list[int] | None = None,
    ) -> ClickResult:
        """Revalidate the captured desktop identity, then issue one left click."""
        plan = self.plan_click(
            action, expected_window=expected_window, expected_screen_size=expected_screen_size,
            allowed_box=allowed_box,
        )
        # Recheck immediately before injection to narrow the focus-change race.
        current_window = self.capture_window_identity()
        current_size = self.screen_size()
        if current_window != plan.window:
            raise DesktopActionError(
                f"active window changed before click: planned {plan.window!r}, current {current_window!r}"
            )
        if current_size != plan.screen_size:
            raise DesktopActionError(
                f"display geometry changed before click: planned {plan.screen_size!r}, current {current_size!r}"
            )
        started = time.perf_counter()
        try:
            self._run(
                ["xdotool", "mousemove", "--sync", str(plan.x), str(plan.y)],
                check=True, capture_output=True, text=True, timeout=3,
            )
            # Pointer movement can change both focus and desktop geometry.
            moved_window = self.capture_window_identity()
            if moved_window != plan.window:
                raise DesktopActionError(
                    f"active window changed during pointer move: planned {plan.window!r}, current {moved_window!r}"
                )
            moved_size = self.screen_size()
            if moved_size != plan.screen_size:
                raise DesktopActionError(
                    f"display geometry changed during pointer move: planned {plan.screen_size!r}, current {moved_size!r}"
                )
            self._run(
                ["xdotool", "click", "--clearmodifiers", "1"],
                check=True, capture_output=True, text=True, timeout=3,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            raise DesktopActionError(f"xdotool failed to issue click: {exc}") from exc
        return ClickResult(
            plan.x, plan.y, plan.screen_size, plan.window, True,
            (time.perf_counter() - started) * 1000,
        )
