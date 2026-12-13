"""Unit and headless GPU tests for Phase 5 UIRenderer (2D quads, 16:9 mapping, Pillow text cache)."""

from __future__ import annotations

import subprocess
import sys

import numpy as np
import pytest
from pyglm import glm

from src.core.input_state import InputState
from src.core.types import Color
from src.core.ui_interface import VIRTUAL_HEIGHT, VIRTUAL_WIDTH, FontRole, TextAlign
from src.render.sandbox import (
    MOUSE_BUTTON_LEFT,
    MockUIOverlay,
    load_mixing_tray_slots,
    load_palette_slots,
)
from src.render.ui_renderer import (
    FONT_PATHS,
    SHADERS_DIR,
    build_ui_ortho_matrix,
    build_ui_quad_vertices,
    get_pil_font,
    rasterize_text_cpu,
    wrap_text_lines,
)
from src.render.window import compute_ui_viewport, window_to_virtual_coords


def _virtual_to_ndc(vx: float, vy: float, fb_w: float, fb_h: float) -> tuple[float, float]:
    clip = build_ui_ortho_matrix(fb_w, fb_h) * glm.vec4(vx, vy, 0.0, 1.0)
    return (float(clip.x), float(clip.y))


class _RecordingUI:
    """Pure-Python mock implementing UI2DRenderer to test MockUIOverlay without OpenGL."""

    def __init__(self) -> None:
        self.sprites: list[tuple[str, float, float, float, float, tuple[float, float, float, float]]] = []
        self.rects: list[tuple[float, float, float, float, tuple[float, float, float, float]]] = []
        self.texts: list[tuple[str, float, float, int, FontRole, TextAlign, float | None]] = []

    def draw_sprite(
        self,
        texture_path: str,
        x: float,
        y: float,
        w: float,
        h: float,
        tint: tuple[float, float, float, float] = (1.0, 1.0, 1.0, 1.0),
    ) -> None:
        self.sprites.append((texture_path, x, y, w, h, tint))

    def draw_rect(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        color: tuple[float, float, float, float],
    ) -> None:
        self.rects.append((x, y, w, h, color))

    def draw_text(
        self,
        text: str,
        x: float,
        y: float,
        size: int,
        font: FontRole = "body",
        color: tuple[float, float, float, float] = (1.0, 1.0, 1.0, 1.0),
        align: TextAlign = "left",
        max_width: float | None = None,
    ) -> None:
        _ = color
        self.texts.append((text, x, y, size, font, align, max_width))


class TestPureCPUUIRenderer:
    def test_quad_vertices_and_shader_files_exist(self) -> None:
        verts = build_ui_quad_vertices()
        assert verts.shape == (6, 4)
        assert verts.dtype == np.float32
        assert np.allclose(verts[:, 0:2], verts[:, 2:4])
        assert verts[:, 0].min() == pytest.approx(0.0)
        assert verts[:, 0].max() == pytest.approx(1.0)
        assert verts[:, 1].min() == pytest.approx(0.0)
        assert verts[:, 1].max() == pytest.approx(1.0)

        assert (SHADERS_DIR / "ui.vert").is_file()
        assert (SHADERS_DIR / "ui.frag").is_file()
        for role, font_path in FONT_PATHS.items():
            assert font_path.is_file(), f"Missing font for {role}: {font_path}"

    @pytest.mark.parametrize(
        ("fb_w", "fb_h"),
        [
            (1920, 1080),  # 16:9 native
            (1280, 720),   # 16:9 scaled
            (2560, 1080),  # 21:9 ultrawide pillarboxed
            (1600, 1200),  # 4:3 letterboxed
            (800, 1000),   # portrait tall letterboxed
        ],
    )
    def test_virtual_to_ndc_exact_inverse_of_window_to_virtual(self, fb_w: int, fb_h: int) -> None:
        # Every screen pixel (px, py) converted via window_to_virtual_coords and then
        # projected via virtual_to_ndc must land back on the exact same framebuffer pixel.
        test_pixels = [
            (0.0, 0.0),
            (fb_w * 0.5, fb_h * 0.5),
            (float(fb_w), float(fb_h)),
            (fb_w * 0.23, fb_h * 0.77),
            (fb_w * 0.81, fb_h * 0.14),
        ]
        for px, py in test_pixels:
            vx, vy = window_to_virtual_coords(px, py, float(fb_w), float(fb_h))
            ndc_x, ndc_y = _virtual_to_ndc(vx, vy, float(fb_w), float(fb_h))
            back_px = (ndc_x + 1.0) * 0.5 * fb_w
            back_py = (1.0 - ndc_y) * 0.5 * fb_h
            assert back_px == pytest.approx(px, abs=1e-3)
            assert back_py == pytest.approx(py, abs=1e-3)

        # Virtual 1920x1080 corners must align with compute_ui_viewport(fb_w, fb_h).
        vp = compute_ui_viewport(float(fb_w), float(fb_h))
        tl_x, tl_y = _virtual_to_ndc(0.0, 0.0, float(fb_w), float(fb_h))
        br_x, br_y = _virtual_to_ndc(float(VIRTUAL_WIDTH), float(VIRTUAL_HEIGHT), float(fb_w), float(fb_h))
        assert (tl_x + 1.0) * 0.5 * fb_w == pytest.approx(vp.x, abs=1e-3)
        assert (1.0 - tl_y) * 0.5 * fb_h == pytest.approx(vp.y, abs=1e-3)
        assert (br_x + 1.0) * 0.5 * fb_w == pytest.approx(vp.x + vp.width, abs=1e-3)
        assert (1.0 - br_y) * 0.5 * fb_h == pytest.approx(vp.y + vp.height, abs=1e-3)

    def test_zero_framebuffer_size_ortho_is_safe(self) -> None:
        mat = build_ui_ortho_matrix(0.0, 0.0)
        assert mat[0][0] == pytest.approx(1.0)
        assert mat[3][3] == pytest.approx(1.0)

    def test_slot_parsers_match_art_txt_files(self) -> None:
        pal = load_palette_slots()
        assert (pal.image_width, pal.image_height) == (660, 460)
        assert len(pal.collected) == 3
        assert len(pal.permanent) == 3
        assert pal.collected[0].cx == pytest.approx(171.0)
        assert pal.collected[0].cy == pytest.approx(136.0)
        assert pal.collected[0].radius == pytest.approx(54.0)
        assert pal.permanent[2].cx == pytest.approx(304.0)
        assert pal.permanent[2].cy == pytest.approx(380.0)
        assert pal.permanent[2].radius == pytest.approx(36.0)

        # Hit-test and rect conversion check at scale 0.5, origin (100, 200)
        rx, ry, rw, rh = pal.collected[0].to_virtual_rect(100.0, 200.0, 0.5)
        assert rw == pytest.approx(54.0)
        assert rh == pytest.approx(54.0)
        cx, cy = pal.collected[0].to_virtual_center(100.0, 200.0, 0.5)
        assert rx == pytest.approx(cx - 27.0)
        assert ry == pytest.approx(cy - 27.0)
        assert pal.collected[0].contains_point(cx, cy, 100.0, 200.0, 0.5) is True
        assert pal.collected[0].contains_point(cx + 30.0, cy, 100.0, 200.0, 0.5) is False

        tray = load_mixing_tray_slots()
        assert (tray.image_width, tray.image_height) == (480, 180)
        assert (tray.input_1.cx, tray.input_1.cy, tray.input_1.radius) == pytest.approx((79.0, 39.0, 27.0))
        assert (tray.input_2.cx, tray.input_2.cy, tray.input_2.radius) == pytest.approx((79.0, 102.0, 26.0))
        assert (tray.result.cx, tray.result.cy, tray.result.radius) == pytest.approx((368.0, 67.0, 68.0))

    def test_text_rasterization_fonts_alignment_wrapping_and_white_rgb(self) -> None:
        cache: dict[tuple[FontRole, int], object] = {}

        # Empty / whitespace / non-positive size -> None (no degenerate 0x0 texture).
        assert rasterize_text_cpu("", 32) is None
        assert rasterize_text_cpu("   \n  ", 32) is None
        assert rasterize_text_cpu("Hello", 0) is None

        # All 3 font roles rasterize with RGB == 255 everywhere and non-zero alpha ink.
        for role in ("body", "italic", "title"):
            r = rasterize_text_cpu("Grisaille — click to close", 36, font=role, font_cache=cache)  # type: ignore[arg-type]
            assert r is not None
            assert r.width > 50 and r.height > 12
            arr = np.frombuffer(r.rgba_bytes, dtype=np.uint8).reshape(r.height, r.width, 4)
            assert int(arr[:, :, :3].min()) == 255, f"Non-white RGB pixel in {role} text bitmap"
            assert int(arr[:, :, 3].max()) > 200, f"No opaque glyph ink rendered for {role}"

        # Horizontal alignment offsets: left near 0, center straddling 0, right mostly negative.
        r_left = rasterize_text_cpu("The Palette", 36, align="left")
        r_center = rasterize_text_cpu("The Palette", 36, align="center")
        r_right = rasterize_text_cpu("The Palette", 36, align="right")
        assert r_left is not None and r_center is not None and r_right is not None
        assert r_left.offset_x >= -6.0 and r_left.offset_x + r_left.width > 80.0
        center_mid = r_center.offset_x + r_center.width * 0.5
        assert abs(center_mid) < 6.0
        assert r_right.offset_x < -80.0 and abs(r_right.offset_x + r_right.width) < 10.0

        # Word wrapping splits long tutorial text into multiple lines within max_width.
        pil_italic = get_pil_font("italic", 24)
        sample = (
            "Drag two colours into the mixing tray. Yellow and blue make green. "
            "Yellow and red make orange. Red and blue make violet."
        )
        wrapped = wrap_text_lines(sample, pil_italic, max_width=280.0)
        assert len(wrapped) >= 4
        for line in wrapped:
            assert pil_italic.getlength(line) <= 285.0

        r_wrap = rasterize_text_cpu(sample, 24, font="italic", align="center", max_width=280.0)
        assert r_wrap is not None
        assert r_wrap.line_count == len(wrapped)
        assert r_wrap.width <= 300

        # Italic 'f' left overhang must stay inside bitmap with non-zero alpha and pad margin.
        r_f = rasterize_text_cpu("f", 40, font="italic")
        assert r_f is not None
        assert r_f.offset_x < 0.0
        arr_f = np.frombuffer(r_f.rgba_bytes, dtype=np.uint8).reshape(r_f.height, r_f.width, 4)
        assert int(arr_f[:, 0, 3].max()) == 0  # left pad intact
        assert int(arr_f[:, -1, 3].max()) == 0  # right pad intact

        # Baseline consistency: 'aaa' (short) and 'Agjy' (tall) align on same baseline at same y.
        r_aaa = rasterize_text_cpu("aaa", 40, font="body")
        r_tall = rasterize_text_cpu("Agjy", 40, font="body")
        assert r_aaa is not None and r_tall is not None
        assert r_aaa.offset_y > r_tall.offset_y  # lowercase starts lower than ascenders

    def test_mock_ui_overlay_hud_note_and_click_hit_testing(self) -> None:
        overlay = MockUIOverlay()
        assert overlay.mode == "off"
        assert overlay.cycle_mode() == "hud"

        # Clicking collected slot 1 (YELLOW) should set pipette_color to YELLOW.
        slot1 = overlay.palette_layout.collected[1]
        cx, cy = slot1.to_virtual_center(overlay.PALETTE_X, overlay.PALETTE_Y, overlay.PALETTE_SCALE)
        inp_click_slot = InputState(mouse_x=cx, mouse_y=cy, mouse_pressed={MOUSE_BUTTON_LEFT})
        overlay.update(inp_click_slot, cursor_locked=False)
        assert overlay.pipette_color is Color.YELLOW
        assert "palette.collected[1]" in overlay.hovered_label

        # Clicking Lady eye cycles watchful -> sees.
        eye_cx = overlay.EYE_X + overlay.EYE_W * 0.5
        eye_cy = overlay.EYE_Y + overlay.EYE_H * 0.5
        inp_click_eye = InputState(mouse_x=eye_cx, mouse_y=eye_cy, mouse_pressed={MOUSE_BUTTON_LEFT})
        overlay.update(inp_click_eye, cursor_locked=False)
        assert overlay.lady_eye_state == "sees"

        rec_hud = _RecordingUI()
        overlay.render(rec_hud, inp_click_slot, fb_size=(1280, 720), cursor_locked=False)
        sprite_paths = [s[0] for s in rec_hud.sprites]
        assert "UI/palette.png" in sprite_paths
        assert "UI/mixing_tray.png" in sprite_paths
        assert "UI/pipette_empty.png" in sprite_paths
        assert "UI/pipette_liquid_mask.png" in sprite_paths
        assert "UI/lady_eye_sees.png" in sprite_paths
        assert {"title", "body", "italic"}.issubset({t[4] for t in rec_hud.texts})

        # Note mode draws 65% black dim rect, centered note_F_rhyme.png, and "click to close".
        assert overlay.cycle_mode() == "note"
        rec_note = _RecordingUI()
        overlay.render(rec_note, InputState(), fb_size=(1280, 720), cursor_locked=False)
        assert any(
            r[0] == 0.0 and r[1] == 0.0 and r[2] == float(VIRTUAL_WIDTH) and r[3] == float(VIRTUAL_HEIGHT)
            and r[4][3] == pytest.approx(0.65)
            for r in rec_note.rects
        )
        assert any(s[0] == "UI/notes/note_F_rhyme.png" for s in rec_note.sprites)
        assert any(t[0] == "click to close" and t[4] == "italic" and t[5] == "center" for t in rec_note.texts)
        assert any(t[6] is not None and t[6] > 0 for t in rec_note.texts)  # max_width wrapping exercised


class TestUIRendererGPU:
    def test_ui_renderer_sprites_rects_text_letterboxing_and_cache_headless_gpu(self) -> None:
        """End-to-end headless OpenGL verification of UIRenderer across aspect ratios and caches."""
        script = """
import tempfile
from pathlib import Path
import numpy as np
from PIL import Image
from src.core.input_state import InputState
from src.core.types import Color
from src.render.sandbox import MockUIOverlay
from src.render.ui_renderer import UIRenderer
from src.render.window import Window

def capture_rgb(win: Window) -> np.ndarray:
    arr = np.asarray(win.capture_framebuffer(), dtype=np.float32)
    _ = win.ctx.error
    return arr

def assert_no_gl_error(win: Window) -> None:
    err = win.ctx.error
    assert err == "GL_NO_ERROR", err

with tempfile.TemporaryDirectory() as tmpdir:
    # Build a 64x64 top=RED, bottom=BLUE PNG to verify top-down UV orientation.
    asym_path = Path(tmpdir) / "asym_top_red_bottom_blue.png"
    arr_tex = np.zeros((64, 64, 4), dtype=np.uint8)
    arr_tex[:32, :, :] = (240, 20, 20, 255)
    arr_tex[32:, :, :] = (20, 40, 240, 255)
    Image.fromarray(arr_tex, mode="RGBA").save(asym_path)

    # 1. Non-16:9 4:3 window (400x300): centered 16:9 rect is 400x225 at y=[37.5, 262.5].
    win = Window(width=400, height=300, visible=False, samples=0)
    try:
        ui = UIRenderer(win.ctx, max_text_cache=3)
        try:
            fb_w, fb_h = win.framebuffer_size
            assert (fb_w, fb_h) == (400, 300)

            # 1a. Letterboxing check: full virtual rect (0,0,1920,1080) leaves top/bottom bars black.
            win.ctx.clear(0.0, 0.0, 0.0, 1.0)
            with ui.frame(fb_w, fb_h):
                ui.draw_rect(0.0, 0.0, 1920.0, 1080.0, (1.0, 1.0, 1.0, 1.0))
            assert_no_gl_error(win)
            img_lb = capture_rgb(win)
            assert img_lb[10, 200].mean() < 5.0, f"Top letterbox margin not black: {img_lb[10, 200]}"
            assert img_lb[290, 200].mean() < 5.0, f"Bottom letterbox margin not black: {img_lb[290, 200]}"
            assert img_lb[150, 200].mean() > 250.0, f"Interior virtual rect not white: {img_lb[150, 200]}"

            # 1b. 65% black dim alpha blending check over white virtual rect.
            win.ctx.clear(0.0, 0.0, 0.0, 1.0)
            with ui.frame(fb_w, fb_h):
                ui.draw_rect(0.0, 0.0, 1920.0, 1080.0, (1.0, 1.0, 1.0, 1.0))
                ui.draw_rect(0.0, 0.0, 1920.0, 1080.0, (0.0, 0.0, 0.0, 0.65))
            assert_no_gl_error(win)
            img_dim = capture_rgb(win)
            # 255 * (1 - 0.65) = 89.25
            assert 78.0 < img_dim[150, 200].mean() < 100.0, f"Expected ~89 dim value, got {img_dim[150, 200]}"

            # 1c. Top-down sprite UV orientation check (top half red, bottom half blue).
            win.ctx.clear(0.0, 0.0, 0.0, 1.0)
            with ui.frame(fb_w, fb_h):
                ui.draw_sprite(str(asym_path), 480.0, 140.0, 960.0, 800.0)
            assert_no_gl_error(win)
            img_uv = capture_rgb(win)
            top_px = img_uv[105, 200]   # upper half of sprite
            bot_px = img_uv[195, 200]   # lower half of sprite
            assert top_px[0] > 200.0 and top_px[2] < 50.0, f"Top half should be red, got {top_px}"
            assert bot_px[2] > 200.0 and bot_px[0] < 50.0, f"Bottom half should be blue, got {bot_px}"

            # 1d. Pipette liquid mask tinting check (red vs blue tint).
            def render_pipette(rgb):
                win.ctx.clear(0.05, 0.05, 0.05, 1.0)
                with ui.frame(fb_w, fb_h):
                    ui.draw_sprite("UI/pipette_empty.png", 660.0, 240.0, 600.0, 600.0)
                    ui.draw_sprite("UI/pipette_liquid_mask.png", 660.0, 240.0, 600.0, 600.0, tint=(*rgb, 1.0))
                assert_no_gl_error(win)
                return capture_rgb(win)

            img_pip_red = render_pipette((0.95, 0.12, 0.12))
            img_pip_blue = render_pipette((0.12, 0.32, 0.95))
            diff = np.abs(img_pip_red - img_pip_blue)
            mask = diff.max(axis=-1) > 25.0
            assert int(mask.sum()) > 20, "Pipette liquid mask produced too few tinted pixels"
            assert (img_pip_red[mask, 0] - img_pip_red[mask, 2]).mean() > 80.0
            assert (img_pip_blue[mask, 2] - img_pip_blue[mask, 0]).mean() > 80.0

            # 1e. Text rendering (all 3 fonts) + cache reuse on color change + LRU eviction at max=3.
            win.ctx.clear(0.0, 0.0, 0.0, 1.0)
            with ui.frame(fb_w, fb_h):
                ui.draw_text("Grisaille", 960.0, 120.0, 96, font="title", color=(1.0, 0.9, 0.6, 1.0), align="center")
                ui.draw_text("Grisaille", 960.0, 120.0, 96, font="title", color=(0.4, 0.8, 1.0, 1.0), align="center")
                assert ui.text_cache_size == 1, f"Color change should reuse text cache, got {ui.text_cache_size}"
                ui.draw_text("Body line", 960.0, 320.0, 72, font="body", color=(1.0, 1.0, 1.0, 1.0), align="center")
                ui.draw_text("Italic wrap sample line", 960.0, 500.0, 64, font="italic", align="center", max_width=520.0)
                assert ui.text_cache_size == 3
                ui.draw_text("Evicts oldest", 960.0, 780.0, 64, font="body", align="center")
                assert ui.text_cache_size == 3, f"LRU failed to cap cache at 3, got {ui.text_cache_size}"
            assert_no_gl_error(win)
            img_txt = capture_rgb(win)
            assert int((img_txt.max(axis=-1) > 40.0).sum()) > 100, "Rendered UI text not visible"

            # 1f. Full MockUIOverlay HUD and NOTE rendering cleanly with zero GL errors.
            overlay = MockUIOverlay()
            overlay.mode = "hud"
            win.ctx.clear(0.1, 0.1, 0.12, 1.0)
            with ui.frame(fb_w, fb_h):
                overlay.render(ui, InputState(mouse_x=960.0, mouse_y=540.0), fb_size=(fb_w, fb_h), cursor_locked=False)
            assert_no_gl_error(win)
            assert ui.last_stats.sprite_draws >= 10
            assert ui.last_stats.text_draws >= 5

            overlay.mode = "note"
            win.ctx.clear(0.1, 0.1, 0.12, 1.0)
            with ui.frame(fb_w, fb_h):
                overlay.render(ui, InputState(mouse_x=960.0, mouse_y=540.0), fb_size=(fb_w, fb_h), cursor_locked=False)
            assert_no_gl_error(win)
            assert ui.last_stats.sprite_draws >= 2
            assert ui.last_stats.rect_draws >= 1
        finally:
            ui.release()
            ui.release()  # idempotent release check
    finally:
        win.close()

    # 2. Ultrawide 21:9 pillarboxing check (640x270 -> 16:9 area is 480x270 centered at x=[80, 560]).
    win_uw = Window(width=640, height=270, visible=False, samples=0)
    try:
        ui_uw = UIRenderer(win_uw.ctx)
        try:
            fb_w, fb_h = win_uw.framebuffer_size
            win_uw.ctx.clear(0.0, 0.0, 0.0, 1.0)
            with ui_uw.frame(fb_w, fb_h):
                ui_uw.draw_rect(0.0, 0.0, 1920.0, 1080.0, (0.2, 0.8, 0.4, 1.0))
            assert_no_gl_error(win_uw)
            img_uw = capture_rgb(win_uw)
            assert img_uw[135, 20].mean() < 5.0, f"Left pillarbox margin not black: {img_uw[135, 20]}"
            assert img_uw[135, 620].mean() < 5.0, f"Right pillarbox margin not black: {img_uw[135, 620]}"
            assert img_uw[135, 320, 1] > 180.0, f"Center green rect missing: {img_uw[135, 320]}"
        finally:
            ui_uw.release()
    finally:
        win_uw.close()
"""
        proc = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"UI GPU test failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
