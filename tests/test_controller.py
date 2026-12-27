"""Unit tests for CursorController smoothing, dwell-click, and pause logic."""

import unittest

from vcc.config import CursorConfig
from vcc.controller import CursorController, OSMouseDriver
from vcc.models import CursorAction, PointerObservation, TrackingMode


class FakeMouse(OSMouseDriver):
    def __init__(self) -> None:
        self._user32 = None
        self.screen_width = 1000
        self.screen_height = 1000
        self.moves: list[tuple[int, int]] = []
        self.left_clicks = 0
        self.right_clicks = 0
        self.scrolls: list[int] = []

    def move(self, x: int, y: int) -> None:
        self.moves.append((x, y))

    def left_click(self) -> None:
        self.left_clicks += 1

    def right_click(self) -> None:
        self.right_clicks += 1

    def scroll(self, delta: int) -> None:
        self.scrolls.append(delta)


class TestCursorController(unittest.TestCase):
    def test_smoothing_and_os_mouse_move(self) -> None:
        cfg = CursorConfig(smoothing_alpha=0.5, deadzone_px=1.0, enable_os_mouse=True, dwell_click_seconds=0.0)
        mouse = FakeMouse()
        ctrl = CursorController(config=cfg, mouse=mouse)

        t1 = ctrl.update(PointerObservation(1.0, True, TrackingMode.HAND, norm_xy=(0.0, 0.0)))
        self.assertEqual((t1.screen_x, t1.screen_y), (0, 0))

        t2 = ctrl.update(PointerObservation(1.1, True, TrackingMode.HAND, norm_xy=(1.0, 1.0)))
        self.assertGreater(t2.screen_x, 400)
        self.assertLess(t2.screen_x, 600)
        self.assertEqual(len(mouse.moves), 2)

    def test_gesture_click_and_cooldown(self) -> None:
        cfg = CursorConfig(click_cooldown_seconds=1.0, enable_os_mouse=True, dwell_click_seconds=0.0)
        mouse = FakeMouse()
        ctrl = CursorController(config=cfg, mouse=mouse)

        t1 = ctrl.update(
            PointerObservation(10.0, True, TrackingMode.HAND, norm_xy=(0.5, 0.5), gesture_hint=CursorAction.LEFT_CLICK)
        )
        self.assertEqual(t1.action, CursorAction.LEFT_CLICK)
        self.assertEqual(mouse.left_clicks, 1)

        # Within cooldown -> suppressed
        t2 = ctrl.update(
            PointerObservation(10.3, True, TrackingMode.HAND, norm_xy=(0.5, 0.5), gesture_hint=CursorAction.LEFT_CLICK)
        )
        self.assertEqual(t2.action, CursorAction.MOVE)
        self.assertEqual(mouse.left_clicks, 1)

    def test_dwell_click_triggers_when_steady(self) -> None:
        cfg = CursorConfig(dwell_click_seconds=0.8, dwell_radius_px=10.0, enable_os_mouse=True)
        mouse = FakeMouse()
        ctrl = CursorController(config=cfg, mouse=mouse)

        ctrl.update(PointerObservation(1.0, True, TrackingMode.HAND, norm_xy=(0.5, 0.5), gesture_hint=CursorAction.MOVE))
        t2 = ctrl.update(PointerObservation(2.0, True, TrackingMode.HAND, norm_xy=(0.5, 0.5), gesture_hint=CursorAction.MOVE))
        self.assertEqual(t2.action, CursorAction.LEFT_CLICK)
        self.assertEqual(mouse.left_clicks, 1)

    def test_paused_blocks_movement(self) -> None:
        cfg = CursorConfig(enable_os_mouse=True)
        mouse = FakeMouse()
        ctrl = CursorController(config=cfg, mouse=mouse)
        ctrl.paused = True
        t = ctrl.update(PointerObservation(1.0, True, TrackingMode.HAND, norm_xy=(0.8, 0.8)))
        self.assertEqual(t.action, CursorAction.PAUSED)
        self.assertEqual(len(mouse.moves), 0)

    def test_right_click_and_scroll_actions(self) -> None:
        cfg = CursorConfig(click_cooldown_seconds=0.5, scroll_step=120, enable_os_mouse=True, dwell_click_seconds=0.0)
        mouse = FakeMouse()
        ctrl = CursorController(config=cfg, mouse=mouse)

        t_rc = ctrl.update(
            PointerObservation(1.0, True, TrackingMode.HAND, norm_xy=(0.5, 0.5), gesture_hint=CursorAction.RIGHT_CLICK)
        )
        self.assertEqual(t_rc.action, CursorAction.RIGHT_CLICK)
        self.assertEqual(mouse.right_clicks, 1)

        t_up = ctrl.update(
            PointerObservation(2.0, True, TrackingMode.HAND, norm_xy=(0.5, 0.5), gesture_hint=CursorAction.SCROLL_UP)
        )
        self.assertEqual(t_up.action, CursorAction.SCROLL_UP)
        t_dn = ctrl.update(
            PointerObservation(3.0, True, TrackingMode.HAND, norm_xy=(0.5, 0.5), gesture_hint=CursorAction.SCROLL_DOWN)
        )
        self.assertEqual(t_dn.action, CursorAction.SCROLL_DOWN)
        self.assertEqual(mouse.scrolls, [120, -120])

    def test_idle_resets_dwell_and_config_update(self) -> None:
        cfg = CursorConfig(dwell_click_seconds=0.8, enable_os_mouse=True)
        cfg.update(enable_os_mouse="false", mirror_x="true", sensitivity="1.5")
        self.assertFalse(cfg.enable_os_mouse)
        self.assertTrue(cfg.mirror_x)
        self.assertEqual(cfg.sensitivity, 1.5)

        mouse = FakeMouse()
        ctrl = CursorController(config=cfg, mouse=mouse)
        ctrl.update(PointerObservation(1.0, True, TrackingMode.HAND, norm_xy=(0.5, 0.5)))
        t_idle = ctrl.update(PointerObservation(1.5, False, TrackingMode.HAND))
        self.assertEqual(t_idle.action, CursorAction.IDLE)
        self.assertFalse(t_idle.detected)
        self.assertIsNone(ctrl._dwell_anchor)


if __name__ == "__main__":
    unittest.main()
