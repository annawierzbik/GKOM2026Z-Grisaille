"""GLFW window, OpenGL 3.3 Core context, InputState capture, and 1920x1080 UI mapping."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from types import TracebackType
from typing import TYPE_CHECKING, Any, Self

from PIL import Image

from src.core.input_state import InputState

if TYPE_CHECKING:
    import moderngl

VIRTUAL_WIDTH: float = 1920.0
VIRTUAL_HEIGHT: float = 1080.0
VIRTUAL_ASPECT: float = VIRTUAL_WIDTH / VIRTUAL_HEIGHT


@dataclass(frozen=True)
class UIViewport:
    """Letterboxed/pillarboxed 16:9 UI rectangle inside an arbitrary window/framebuffer."""

    x: float
    y: float
    width: float
    height: float
    scale: float


def compute_ui_viewport(
    surface_width: float,
    surface_height: float,
    virtual_width: float = VIRTUAL_WIDTH,
    virtual_height: float = VIRTUAL_HEIGHT,
) -> UIViewport:
    """Compute the centered aspect-preserving 16:9 UI rect inside a surface.

    The 3D scene always renders across the full framebuffer, while the 2D UI layer
    and virtual mouse coordinates share this centered 1920x1080 region.
    """
    if surface_width <= 0.0 or surface_height <= 0.0 or virtual_width <= 0.0 or virtual_height <= 0.0:
        return UIViewport(x=0.0, y=0.0, width=0.0, height=0.0, scale=0.0)

    scale = min(surface_width / virtual_width, surface_height / virtual_height)
    vp_width = virtual_width * scale
    vp_height = virtual_height * scale
    vp_x = (surface_width - vp_width) * 0.5
    vp_y = (surface_height - vp_height) * 0.5
    return UIViewport(x=vp_x, y=vp_y, width=vp_width, height=vp_height, scale=scale)


def window_to_virtual_coords(
    cursor_x: float,
    cursor_y: float,
    window_width: float,
    window_height: float,
    *,
    virtual_width: float = VIRTUAL_WIDTH,
    virtual_height: float = VIRTUAL_HEIGHT,
    clamp: bool = False,
) -> tuple[float, float]:
    """Convert GLFW window cursor coordinates (top-left origin) to virtual 1920x1080 space.

    When the window aspect ratio differs from 16:9, coordinates inside the centered 16:9
    UI area map to [0, 1920] x [0, 1080], while coordinates in the letterbox/pillarbox
    margins fall outside that range (unless ``clamp=True``).
    """
    vp = compute_ui_viewport(window_width, window_height, virtual_width, virtual_height)
    if vp.scale <= 0.0:
        return (0.0, 0.0)

    vx = (cursor_x - vp.x) / vp.scale
    vy = (cursor_y - vp.y) / vp.scale

    if clamp:
        vx = max(0.0, min(virtual_width, vx))
        vy = max(0.0, min(virtual_height, vy))

    return (vx, vy)


class InputTracker:
    """Pure state machine tracking pressed/held keys, mouse buttons, delta and scroll.

    Separated from GLFW callbacks so input transitions can be unit-tested without an OS window.
    """

    def __init__(self) -> None:
        self._keys_down: set[int] = set()
        self._keys_pressed: set[int] = set()
        self._mouse_down: set[int] = set()
        self._mouse_pressed: set[int] = set()
        self._mouse_released: set[int] = set()
        self._mouse_dx: float = 0.0
        self._mouse_dy: float = 0.0
        self._scroll_y: float = 0.0
        self._last_cursor_pos: tuple[float, float] | None = None

    def on_key(self, key: int, pressed: bool, is_repeat: bool = False) -> None:
        if key < 0:
            return
        if pressed:
            if not is_repeat and key not in self._keys_down:
                self._keys_pressed.add(key)
            self._keys_down.add(key)
        else:
            self._keys_down.discard(key)

    def on_mouse_button(self, button: int, pressed: bool) -> None:
        if button < 0:
            return
        if pressed:
            if button not in self._mouse_down:
                self._mouse_pressed.add(button)
            self._mouse_down.add(button)
        else:
            self._mouse_down.discard(button)
            self._mouse_released.add(button)

    def on_cursor_move(self, xpos: float, ypos: float) -> None:
        if self._last_cursor_pos is not None:
            self._mouse_dx += xpos - self._last_cursor_pos[0]
            self._mouse_dy += ypos - self._last_cursor_pos[1]
        self._last_cursor_pos = (xpos, ypos)

    def on_scroll(self, yoffset: float) -> None:
        self._scroll_y += yoffset

    def reset_cursor_reference(self) -> None:
        """Drop stored cursor position to avoid delta spikes on lock/fullscreen changes."""
        self._last_cursor_pos = None

    def clear_held(self) -> None:
        """Clear held keys/buttons (e.g. when the window loses focus)."""
        self._keys_down.clear()
        self._mouse_down.clear()
        self._last_cursor_pos = None

    def begin_poll(self) -> None:
        """Reset per-frame transient events before polling OS events."""
        self._keys_pressed.clear()
        self._mouse_pressed.clear()
        self._mouse_released.clear()
        self._mouse_dx = 0.0
        self._mouse_dy = 0.0
        self._scroll_y = 0.0

    def snapshot(
        self,
        cursor_x: float,
        cursor_y: float,
        window_width: float,
        window_height: float,
    ) -> InputState:
        """Build an immutable-style per-frame InputState snapshot."""
        vx, vy = window_to_virtual_coords(cursor_x, cursor_y, window_width, window_height)
        return InputState(
            keys_down=set(self._keys_down),
            keys_pressed=set(self._keys_pressed),
            mouse_down=set(self._mouse_down),
            mouse_pressed=set(self._mouse_pressed),
            mouse_released=set(self._mouse_released),
            mouse_x=vx,
            mouse_y=vy,
            mouse_dx=self._mouse_dx,
            mouse_dy=self._mouse_dy,
            scroll_y=self._scroll_y,
        )


class Window:
    """GLFW window + ModernGL 3.3 Core context implementing ``WindowControl``."""

    def __init__(
        self,
        width: int = 1280,
        height: int = 720,
        title: str = "Grisaille",
        *,
        vsync: bool = True,
        samples: int = 4,
        visible: bool = True,
        max_dt: float = 0.1,
    ) -> None:
        import glfw
        import moderngl

        self._glfw = glfw
        self._closed = False
        self._glfw_initialized = False
        self._handle: Any = None
        self._ctx: moderngl.Context | None = None
        self._title = title
        self._vsync = vsync
        self._max_dt = max_dt

        self._cursor_locked = False
        self._is_fullscreen = False
        self._windowed_bounds: tuple[int, int, int, int] = (100, 100, width, height)
        self._input = InputTracker()

        self._last_time: float = 0.0
        self._fps: float = 0.0
        self._fps_accum_time: float = 0.0
        self._fps_accum_frames: int = 0

        if not glfw.init():
            raise RuntimeError("Failed to initialize GLFW")
        self._glfw_initialized = True

        try:
            glfw.window_hint(glfw.CONTEXT_VERSION_MAJOR, 3)
            glfw.window_hint(glfw.CONTEXT_VERSION_MINOR, 3)
            glfw.window_hint(glfw.OPENGL_PROFILE, glfw.OPENGL_CORE_PROFILE)
            glfw.window_hint(glfw.OPENGL_FORWARD_COMPAT, True)
            glfw.window_hint(glfw.VISIBLE, glfw.TRUE if visible else glfw.FALSE)
            if samples > 0:
                glfw.window_hint(glfw.SAMPLES, samples)

            handle = glfw.create_window(width, height, title, None, None)
            if handle is None:
                raise RuntimeError("Failed to create GLFW window (OpenGL 3.3 Core required)")
            self._handle = handle

            glfw.make_context_current(handle)
            glfw.swap_interval(1 if vsync else 0)

            self._ctx = moderngl.create_context()
            self._sync_viewport()
            self._install_callbacks()

            pos_x, pos_y = glfw.get_window_pos(handle)
            win_w, win_h = glfw.get_window_size(handle)
            self._windowed_bounds = (pos_x, pos_y, win_w, win_h)
            self._last_time = glfw.get_time()
        except Exception:
            self.close()
            raise

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()

    @property
    def ctx(self) -> moderngl.Context:
        if self._ctx is None:
            raise RuntimeError("Window has been closed")
        return self._ctx

    @property
    def handle(self) -> Any:
        return self._handle

    @property
    def window_size(self) -> tuple[int, int]:
        return self._glfw.get_window_size(self._handle)

    @property
    def framebuffer_size(self) -> tuple[int, int]:
        return self._glfw.get_framebuffer_size(self._handle)

    @property
    def aspect_ratio(self) -> float:
        fb_w, fb_h = self.framebuffer_size
        if fb_w <= 0 or fb_h <= 0:
            return VIRTUAL_ASPECT
        return fb_w / fb_h

    @property
    def ui_viewport(self) -> UIViewport:
        fb_w, fb_h = self.framebuffer_size
        return compute_ui_viewport(float(fb_w), float(fb_h))

    @property
    def is_minimized(self) -> bool:
        fb_w, fb_h = self.framebuffer_size
        return fb_w == 0 or fb_h == 0

    @property
    def is_fullscreen(self) -> bool:
        return self._is_fullscreen

    @property
    def cursor_locked(self) -> bool:
        return self._cursor_locked

    @property
    def fps(self) -> float:
        return self._fps

    @property
    def should_close(self) -> bool:
        return bool(self._glfw.window_should_close(self._handle))

    def set_title(self, title: str) -> None:
        self._title = title
        self._glfw.set_window_title(self._handle, title)

    # --- WindowControl protocol ---

    def set_cursor_locked(self, locked: bool) -> None:
        if locked == self._cursor_locked:
            return
        glfw = self._glfw
        self._cursor_locked = locked
        mode = glfw.CURSOR_DISABLED if locked else glfw.CURSOR_NORMAL
        glfw.set_input_mode(self._handle, glfw.CURSOR, mode)
        if glfw.raw_mouse_motion_supported():
            glfw.set_input_mode(
                self._handle,
                glfw.RAW_MOUSE_MOTION,
                glfw.TRUE if locked else glfw.FALSE,
            )
        self._input.reset_cursor_reference()

    def request_close(self) -> None:
        self._glfw.set_window_should_close(self._handle, True)

    def toggle_fullscreen(self) -> None:
        glfw = self._glfw
        if not self._is_fullscreen:
            pos_x, pos_y = glfw.get_window_pos(self._handle)
            win_w, win_h = glfw.get_window_size(self._handle)
            self._windowed_bounds = (pos_x, pos_y, win_w, win_h)

            monitor = self._pick_current_monitor()
            if monitor is None:
                return
            mode = glfw.get_video_mode(monitor)
            glfw.set_window_monitor(
                self._handle,
                monitor,
                0,
                0,
                mode.size.width,
                mode.size.height,
                mode.refresh_rate,
            )
            self._is_fullscreen = True
        else:
            pos_x, pos_y, win_w, win_h = self._windowed_bounds
            glfw.set_window_monitor(
                self._handle,
                None,
                pos_x,
                pos_y,
                max(320, win_w),
                max(240, win_h),
                0,
            )
            self._is_fullscreen = False

        glfw.swap_interval(1 if self._vsync else 0)
        self._sync_viewport()
        self._input.reset_cursor_reference()

    # --- Frame lifecycle ---

    def poll_input(self) -> InputState:
        """Poll OS events and return the current frame's InputState."""
        glfw = self._glfw
        self._input.begin_poll()
        glfw.poll_events()

        cursor_x, cursor_y = glfw.get_cursor_pos(self._handle)
        win_w, win_h = glfw.get_window_size(self._handle)
        return self._input.snapshot(cursor_x, cursor_y, float(win_w), float(win_h))

    def tick(self) -> float:
        """Advance frame timer, update smoothed FPS and return clamped dt in seconds."""
        now = self._glfw.get_time()
        raw_dt = max(0.0, now - self._last_time)
        self._last_time = now

        self._fps_accum_time += raw_dt
        self._fps_accum_frames += 1
        if self._fps_accum_time >= 0.25:
            self._fps = self._fps_accum_frames / self._fps_accum_time
            self._fps_accum_time = 0.0
            self._fps_accum_frames = 0
        elif self._fps == 0.0 and raw_dt > 0.0:
            self._fps = 1.0 / raw_dt

        return min(raw_dt, self._max_dt)

    def sync_viewport(self) -> tuple[int, int]:
        """Update ModernGL viewport to the current framebuffer dimensions."""
        return self._sync_viewport()

    def swap_buffers(self) -> None:
        self._glfw.swap_buffers(self._handle)

    def capture_framebuffer(self) -> Image.Image:
        """Read the current default OpenGL framebuffer into a top-down RGB Pillow image."""
        fb_w, fb_h = self.framebuffer_size
        if fb_w <= 0 or fb_h <= 0:
            raise RuntimeError("Cannot capture framebuffer while window is minimized")
        raw = self.ctx.screen.read(components=3, alignment=1)
        image = Image.frombytes("RGB", (fb_w, fb_h), raw)
        return image.transpose(Image.Transpose.FLIP_TOP_BOTTOM)

    def save_framebuffer_png(self, output_path: Path) -> Path:
        """Capture the current framebuffer and save it as a PNG file."""
        output_path.parent.mkdir(parents=True, exist_ok=True)
        image = self.capture_framebuffer()
        image.save(output_path, format="PNG")
        return output_path

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True

        if self._ctx is not None:
            self._ctx.release()
            self._ctx = None
        if self._handle is not None:
            self._glfw.destroy_window(self._handle)
            self._handle = None
        if self._glfw_initialized:
            self._glfw.terminate()
            self._glfw_initialized = False

    # --- Internal helpers ---

    def _sync_viewport(self) -> tuple[int, int]:
        fb_w, fb_h = self._glfw.get_framebuffer_size(self._handle)
        if self._ctx is not None and fb_w > 0 and fb_h > 0:
            self._ctx.viewport = (0, 0, fb_w, fb_h)
        return (fb_w, fb_h)

    def _pick_current_monitor(self) -> Any:
        """Return the monitor containing the largest area of the window (or primary)."""
        glfw = self._glfw
        monitors = glfw.get_monitors()
        if not monitors:
            return glfw.get_primary_monitor()

        wx, wy = glfw.get_window_pos(self._handle)
        ww, wh = glfw.get_window_size(self._handle)
        cx = wx + ww * 0.5
        cy = wy + wh * 0.5

        for mon in monitors:
            mx, my = glfw.get_monitor_pos(mon)
            mode = glfw.get_video_mode(mon)
            if mx <= cx < mx + mode.size.width and my <= cy < my + mode.size.height:
                return mon

        return glfw.get_primary_monitor()

    def _install_callbacks(self) -> None:
        glfw = self._glfw

        def _on_key(_win: Any, key: int, _scancode: int, action: int, _mods: int) -> None:
            if action == glfw.PRESS:
                self._input.on_key(key, pressed=True, is_repeat=False)
            elif action == glfw.REPEAT:
                self._input.on_key(key, pressed=True, is_repeat=True)
            elif action == glfw.RELEASE:
                self._input.on_key(key, pressed=False)

        def _on_mouse_button(_win: Any, button: int, action: int, _mods: int) -> None:
            if action == glfw.PRESS:
                self._input.on_mouse_button(button, pressed=True)
            elif action == glfw.RELEASE:
                self._input.on_mouse_button(button, pressed=False)

        def _on_cursor_pos(_win: Any, xpos: float, ypos: float) -> None:
            self._input.on_cursor_move(xpos, ypos)

        def _on_scroll(_win: Any, _xoffset: float, yoffset: float) -> None:
            self._input.on_scroll(yoffset)

        def _on_framebuffer_size(_win: Any, width: int, height: int) -> None:
            if self._ctx is not None and width > 0 and height > 0:
                self._ctx.viewport = (0, 0, width, height)

        def _on_window_focus(_win: Any, focused: int) -> None:
            if not focused:
                self._input.clear_held()

        glfw.set_key_callback(self._handle, _on_key)
        glfw.set_mouse_button_callback(self._handle, _on_mouse_button)
        glfw.set_cursor_pos_callback(self._handle, _on_cursor_pos)
        glfw.set_scroll_callback(self._handle, _on_scroll)
        glfw.set_framebuffer_size_callback(self._handle, _on_framebuffer_size)
        glfw.set_window_focus_callback(self._handle, _on_window_focus)
