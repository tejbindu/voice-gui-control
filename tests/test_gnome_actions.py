"""Unit checks for GNOME click validation and desktop identity guards."""

from __future__ import annotations

import subprocess
import unittest

from voice_control.gnome_actions import DesktopActionError, GnomeActionExecutor, WindowIdentity


class FakeRunner:
    def __init__(
        self,
        *,
        active_ids: tuple[str, ...] = ("42", "42", "42"),
        titles: tuple[str, ...] = ("Files", "Files", "Files"),
        geometries: tuple[str, ...] = ("1280 720",) * 5,
    ):
        self.calls: list[list[str]] = []
        self.active_ids = iter(active_ids)
        self.titles = iter(titles)
        self.geometries = iter(geometries)

    def __call__(self, args, **kwargs):
        self.calls.append(args)
        if args[1:] == ["getdisplaygeometry"]:
            stdout = next(self.geometries) + "\n"
        elif args[1:] == ["getactivewindow"]:
            stdout = next(self.active_ids) + "\n"
        elif args[1] == "getwindowname":
            stdout = next(self.titles) + "\n"
        else:
            stdout = ""
        return subprocess.CompletedProcess(args, 0, stdout, "")


class GnomeActionTest(unittest.TestCase):
    def executor(self, runner):
        return GnomeActionExecutor(runner, {"XDG_SESSION_TYPE": "x11", "DISPLAY": ":0"})

    def test_plan_maps_normalized_coordinates_without_input(self):
        runner = FakeRunner()
        executor = self.executor(runner)
        plan = executor.plan_click(
            {"type": "click", "x": 0.5, "y": 0.25},
            expected_window=WindowIdentity("42", "Files"),
            expected_screen_size=(1280, 720),
        )
        self.assertEqual((plan.x, plan.y), (640, 180))
        self.assertEqual(plan.window, WindowIdentity("42", "Files"))
        self.assertFalse(any(call[1] in {"mousemove", "click"} for call in runner.calls))

    def test_click_rechecks_window_and_issues_one_left_click(self):
        runner = FakeRunner(active_ids=("42", "42", "42", "42"), titles=("Files", "Files", "Files", "Files"))
        result = self.executor(runner).click(
            {"type": "click", "x": 0.999, "y": 0.999},
            expected_window=WindowIdentity("42", "Files"),
            expected_screen_size=(1280, 720),
        )
        self.assertEqual((result.x, result.y), (1278, 719))
        self.assertTrue(result.acknowledged)
        self.assertIn(["xdotool", "mousemove", "--sync", "1278", "719"], runner.calls)
        self.assertIn(["xdotool", "click", "--clearmodifiers", "1"], runner.calls)

    def test_boolean_and_out_of_range_coordinates_are_rejected(self):
        for value in (True, float("nan"), -0.1, 1.0):
            with self.subTest(value=value):
                with self.assertRaises(DesktopActionError):
                    self.executor(FakeRunner()).plan_click({"type": "click", "x": value, "y": 0.5})

    def test_different_display_size_is_rejected_before_injection(self):
        runner = FakeRunner()
        with self.assertRaisesRegex(DesktopActionError, "display geometry changed"):
            self.executor(runner).click(
                {"type": "click", "x": 0.5, "y": 0.5}, expected_screen_size=(1920, 1080)
            )
        self.assertFalse(any(call[1] in {"mousemove", "click"} for call in runner.calls))

    def test_changed_active_window_is_rejected_before_click(self):
        runner = FakeRunner(active_ids=("42", "99"), titles=("Files", "Browser"))
        with self.assertRaisesRegex(DesktopActionError, "active window changed"):
            self.executor(runner).click(
                {"type": "click", "x": 0.5, "y": 0.5},
                expected_window=WindowIdentity("42", "Files"),
            )
        self.assertFalse(any(call[1] == "click" for call in runner.calls))

    def test_wayland_is_refused(self):
        executor = GnomeActionExecutor(FakeRunner(), {"XDG_SESSION_TYPE": "wayland", "DISPLAY": ":0"})
        with self.assertRaisesRegex(DesktopActionError, "Xorg session"):
            executor.screen_size()

    def test_only_exact_click_action_shape_is_accepted(self):
        for action in (
            {"type": "double_click", "x": 0.5, "y": 0.5},
            {"type": "click", "x": 0.5, "y": 0.5, "button": 3},
            {"type": "click", "x": 0.5},
        ):
            with self.subTest(action=action), self.assertRaises(DesktopActionError):
                self.executor(FakeRunner()).plan_click(action)

    def test_focus_change_after_pointer_move_prevents_click(self):
        runner = FakeRunner(active_ids=("42", "42", "99"), titles=("Files", "Files", "Browser"))
        with self.assertRaisesRegex(DesktopActionError, "during pointer move"):
            self.executor(runner).click(
                {"type": "click", "x": 0.5, "y": 0.5},
                expected_window=WindowIdentity("42", "Files"),
            )
        self.assertFalse(any(call[1] == "click" for call in runner.calls))

    def test_geometry_change_after_pointer_move_prevents_click(self):
        runner = FakeRunner(
            active_ids=("42", "42", "42"),
            titles=("Files", "Files", "Files"),
            geometries=("1280 720", "1280 720", "1024 768"),
        )
        with self.assertRaisesRegex(DesktopActionError, "display geometry changed during pointer move"):
            self.executor(runner).click(
                {"type": "click", "x": 0.5, "y": 0.5},
                expected_window=WindowIdentity("42", "Files"),
                expected_screen_size=(1280, 720),
            )
        self.assertFalse(any(call[1] == "click" for call in runner.calls))


if __name__ == "__main__":
    unittest.main()
