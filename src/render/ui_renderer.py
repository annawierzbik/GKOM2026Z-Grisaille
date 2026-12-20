"""2D UI renderer implementing ``UI2DRenderer`` in virtual 1920x1080 space.

Preserves 16:9 aspect ratio centered inside any framebuffer (matching
``compute_ui_viewport`` / ``window_to_virtual_coords`` in ``window.py``),
caches UI sprite textures and Pillow-rasterized text textures (LRU), and
keeps all projection and text-rasterization helpers OpenGL-free
for fast CPU unit testing.
"""

from __future__ import annotations

import math
from collections import OrderedDict
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import moderngl
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from pyglm import glm

from src.core.ui_interface import VIRTUAL_HEIGHT, VIRTUAL_WIDTH, FontRole, TextAlign
from src.render.window import UIViewport, compute_ui_viewport

REPO_ROOT = Path(__file__).resolve().parents[2]
SHADERS_DIR = REPO_ROOT / "shaders"
UI_DIR = REPO_ROOT / "UI"

FONT_PATHS: dict[FontRole, Path] = {
    "body": UI_DIR / "CormorantGaramond-600-normal.ttf",
    "italic": UI_DIR / "CormorantGaramond-500-italic.ttf",
    "title": UI_DIR / "unifrakturmaguntia.ttf",
}

_VALID_ALIGNS: tuple[TextAlign, ...] = ("left", "center", "right")


@dataclass(frozen=True)
class RasterizedText:
    """CPU-side white-RGB + grayscale-alpha bitmap for cached UI text rendering."""

    width: int
    height: int
    offset_x: float
    offset_y: float
    line_count: int
    rgba_bytes: bytes


@dataclass
class UIRenderStats:
    """Per-frame 2D UI draw counters and cache occupancy."""

    draw_calls: int = 0
    sprite_draws: int = 0
    rect_draws: int = 0
    text_draws: int = 0
    sprite_cache_size: int = 0
    text_cache_size: int = 0

    def as_dict(self) -> dict[str, int]:
        return {
            "draw_calls": self.draw_calls,
            "sprite_draws": self.sprite_draws,
            "rect_draws": self.rect_draws,
            "text_draws": self.text_draws,
            "sprite_cache_size": self.sprite_cache_size,
            "text_cache_size": self.text_cache_size,
        }


@dataclass
class _CachedTextTexture:
    texture: moderngl.Texture
    width: int
    height: int
    offset_x: float
    offset_y: float


# ---------------------------------------------------------------------------
# Pure CPU helpers (no OpenGL/GLFW imports, unit-testable)
# ---------------------------------------------------------------------------


def build_ui_quad_vertices() -> np.ndarray:
    """Build 6 ``(pos_x, pos_y, u, v)`` float32 vertices covering ``[0, 1]^2`` with top-down UVs."""
    return np.array(
        [
            [0.0, 0.0, 0.0, 0.0],
            [1.0, 0.0, 1.0, 0.0],
            [1.0, 1.0, 1.0, 1.0],
            [0.0, 0.0, 0.0, 0.0],
            [1.0, 1.0, 1.0, 1.0],
            [0.0, 1.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )


def build_ui_ortho_matrix(
    fb_width: float,
    fb_height: float,
    *,
    virtual_width: float = float(VIRTUAL_WIDTH),
    virtual_height: float = float(VIRTUAL_HEIGHT),
) -> glm.mat4:
    """Build an orthographic matrix mapping virtual 1920x1080 coords to centered 16:9 NDC.

    Because the projection spans the full framebuffer while keeping the virtual
    ``[0, 1920] x [0, 1080]`` rect centered inside ``compute_ui_viewport(fb_width, fb_height)``,
    every virtual coordinate is the exact inverse of ``window_to_virtual_coords()``.
    """
    vp = compute_ui_viewport(fb_width, fb_height, virtual_width, virtual_height)
    if vp.scale <= 0.0:
        return glm.mat4(1.0)

    left = -vp.x / vp.scale
    right = (fb_width - vp.x) / vp.scale
    top = -vp.y / vp.scale
    bottom = (fb_height - vp.y) / vp.scale
    return glm.ortho(left, right, bottom, top, -1.0, 1.0)


def resolve_asset_path(texture_path: str | Path, asset_root: Path = REPO_ROOT) -> Path:
    """Resolve a repository-relative or absolute UI asset path."""
    raw = Path(texture_path)
    if raw.is_absolute():
        return raw.resolve()
    return (asset_root / raw).resolve()


def load_rgba_image_cpu(path: Path) -> tuple[int, int, bytes]:
    """Decode an image file into top-down tightly packed RGBA8 bytes."""
    with Image.open(path) as img:
        rgba = img.convert("RGBA")
        return (rgba.width, rgba.height, rgba.tobytes())


def get_pil_font(
    font: FontRole,
    size: int,
    *,
    font_cache: dict[tuple[FontRole, int], ImageFont.FreeTypeFont] | None = None,
    font_paths: dict[FontRole, Path] = FONT_PATHS,
) -> ImageFont.FreeTypeFont:
    """Load and optionally cache a Pillow TrueType font for the requested ``FontRole``."""
    if font not in font_paths:
        raise ValueError(f"Unknown FontRole {font!r}; expected one of {tuple(font_paths.keys())}")
    clamped_size = max(1, int(size))
    key = (font, clamped_size)
    if font_cache is not None and key in font_cache:
        return font_cache[key]

    ttf_path = font_paths[font]
    if not ttf_path.is_file():
        raise FileNotFoundError(f"Missing UI font file for role {font!r}: {ttf_path}")

    loaded = ImageFont.truetype(str(ttf_path), clamped_size)
    if font_cache is not None:
        font_cache[key] = loaded
    return loaded


def _break_long_word(word: str, pil_font: ImageFont.FreeTypeFont, max_width: float) -> list[str]:
    """Break a single word that exceeds ``max_width`` into character chunks."""
    chunks: list[str] = []
    current = ""
    for ch in word:
        candidate = current + ch
        if current and pil_font.getlength(candidate) > max_width:
            chunks.append(current)
            current = ch
        else:
            current = candidate
    if current:
        chunks.append(current)
    return chunks


def wrap_text_lines(
    text: str,
    pil_font: ImageFont.FreeTypeFont,
    max_width: float | None,
) -> list[str]:
    """Split text into lines honoring explicit newlines and optional ``max_width`` word wrap."""
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    paragraphs = normalized.split("\n")

    if max_width is None or max_width <= 0.0:
        return paragraphs

    lines: list[str] = []
    for paragraph in paragraphs:
        if not paragraph.strip():
            lines.append("")
            continue

        words = paragraph.split()
        current = ""
        for word in words:
            if not current:
                if pil_font.getlength(word) <= max_width:
                    current = word
                else:
                    parts = _break_long_word(word, pil_font, max_width)
                    lines.extend(parts[:-1])
                    current = parts[-1]
                continue

            candidate = f"{current} {word}"
            if pil_font.getlength(candidate) <= max_width:
                current = candidate
            else:
                lines.append(current)
                if pil_font.getlength(word) <= max_width:
                    current = word
                else:
                    parts = _break_long_word(word, pil_font, max_width)
                    lines.extend(parts[:-1])
                    current = parts[-1]

        if current:
            lines.append(current)

    return lines


def rasterize_text_cpu(
    text: str,
    size: int,
    font: FontRole = "body",
    align: TextAlign = "left",
    max_width: float | None = None,
    *,
    font_cache: dict[tuple[FontRole, int], ImageFont.FreeTypeFont] | None = None,
    font_paths: dict[FontRole, Path] = FONT_PATHS,
) -> RasterizedText | None:
    """Rasterize multi-line aligned text into a white-RGB + alpha RGBA8 bitmap.

    White RGB across every pixel (including transparent borders) eliminates dark
    halos during bilinear GPU filtering and allows tinting/fading via ``u_color``
    without invalidating the texture cache.
    """
    if align not in _VALID_ALIGNS:
        raise ValueError(f"Unsupported TextAlign {align!r}; expected one of {_VALID_ALIGNS}")
    if not text or size <= 0:
        return None

    pil_font = get_pil_font(font, size, font_cache=font_cache, font_paths=font_paths)
    lines = wrap_text_lines(text, pil_font, max_width)

    ascent, descent = pil_font.getmetrics()
    line_step = max(1, round((ascent + descent) * 1.18))

    positioned: list[tuple[str, float, float]] = []
    min_x = math.inf
    min_y = math.inf
    max_x = -math.inf
    max_y = -math.inf

    for idx, line in enumerate(lines):
        if not line:
            continue
        advance_w = float(pil_font.getlength(line))
        if align == "left":
            lx = 0.0
        elif align == "center":
            lx = -advance_w * 0.5
        else:
            lx = -advance_w
        ly = float(idx * line_step)

        bbox = pil_font.getbbox(line, anchor="la")
        if bbox is None:
            continue
        bx0, by0, bx1, by1 = bbox
        if bx1 <= bx0 or by1 <= by0:
            continue

        min_x = min(min_x, lx + bx0)
        min_y = min(min_y, ly + by0)
        max_x = max(max_x, lx + bx1)
        max_y = max(max_y, ly + by1)
        positioned.append((line, lx, ly))

    if not positioned or not math.isfinite(min_x):
        return None

    pad = 2
    origin_x = math.floor(min_x) - pad
    origin_y = math.floor(min_y) - pad
    tex_w = max(1, math.ceil(max_x) + pad - origin_x)
    tex_h = max(1, math.ceil(max_y) + pad - origin_y)

    mask = Image.new("L", (tex_w, tex_h), 0)
    drawer = ImageDraw.Draw(mask)
    for line, lx, ly in positioned:
        drawer.text((lx - origin_x, ly - origin_y), line, fill=255, font=pil_font, anchor="la")

    rgba = np.full((tex_h, tex_w, 4), 255, dtype=np.uint8)
    rgba[:, :, 3] = np.asarray(mask, dtype=np.uint8)

    return RasterizedText(
        width=tex_w,
        height=tex_h,
        offset_x=float(origin_x),
        offset_y=float(origin_y),
        line_count=len(lines),
        rgba_bytes=rgba.tobytes(),
    )


# ---------------------------------------------------------------------------
# GPU 2D UI Renderer (implements src.core.ui_interface.UI2DRenderer)
# ---------------------------------------------------------------------------


class UIRenderer:
    """ModernGL 2D UI renderer implementing ``src.core.ui_interface.UI2DRenderer``."""

    def __init__(
        self,
        ctx: moderngl.Context,
        *,
        shaders_dir: Path = SHADERS_DIR,
        asset_root: Path = REPO_ROOT,
        max_text_cache: int = 256,
    ) -> None:
        self._ctx = ctx
        self._asset_root = asset_root
        self._max_text_cache = max(1, int(max_text_cache))
        self._released = False

        ui_vert = (shaders_dir / "ui.vert").read_text(encoding="utf-8")
        ui_frag = (shaders_dir / "ui.frag").read_text(encoding="utf-8")
        self._prog = ctx.program(vertex_shader=ui_vert, fragment_shader=ui_frag)
        self._prog["u_tex"].value = 0

        quad_verts = build_ui_quad_vertices()
        self._quad_vbo = ctx.buffer(quad_verts.tobytes())
        self._quad_vao = ctx.vertex_array(
            self._prog,
            [(self._quad_vbo, "2f 2f", "in_pos", "in_uv")],
        )

        # 1x1 opaque white texture used by draw_rect().
        self._white_tex = ctx.texture((1, 1), 4, bytes((255, 255, 255, 255)))
        self._white_tex.repeat_x = False
        self._white_tex.repeat_y = False

        self._sprite_cache: dict[Path, moderngl.Texture] = {}
        self._font_cache: dict[tuple[FontRole, int], ImageFont.FreeTypeFont] = {}
        self._text_cache: OrderedDict[
            tuple[str, int, FontRole, TextAlign, float | None],
            _CachedTextTexture,
        ] = OrderedDict()

        self._in_frame = False
        self._fb_size: tuple[int, int] = (VIRTUAL_WIDTH, VIRTUAL_HEIGHT)
        self._ui_viewport: UIViewport = compute_ui_viewport(float(VIRTUAL_WIDTH), float(VIRTUAL_HEIGHT))
        self._proj: glm.mat4 = build_ui_ortho_matrix(float(VIRTUAL_WIDTH), float(VIRTUAL_HEIGHT))
        self._stats = UIRenderStats()

    @property
    def ui_viewport(self) -> UIViewport:
        return self._ui_viewport

    @property
    def sprite_cache_size(self) -> int:
        return len(self._sprite_cache)

    @property
    def text_cache_size(self) -> int:
        return len(self._text_cache)

    @property
    def last_stats(self) -> UIRenderStats:
        return self._stats

    def begin_frame(self, fb_width: int, fb_height: int) -> None:
        """Prepare OpenGL state and 16:9 orthographic projection for a 2D UI frame."""
        if fb_width <= 0 or fb_height <= 0:
            self._in_frame = False
            return

        self._fb_size = (int(fb_width), int(fb_height))
        self._ui_viewport = compute_ui_viewport(float(fb_width), float(fb_height))
        self._proj = build_ui_ortho_matrix(float(fb_width), float(fb_height))
        self._stats = UIRenderStats(
            sprite_cache_size=len(self._sprite_cache),
            text_cache_size=len(self._text_cache),
        )

        ctx = self._ctx
        ctx.viewport = (0, 0, int(fb_width), int(fb_height))
        ctx.disable(moderngl.DEPTH_TEST | moderngl.CULL_FACE)
        ctx.enable(moderngl.BLEND)
        ctx.blend_func = (moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA)
        ctx.depth_mask = False

        self._prog["u_proj"].write(self._proj.to_bytes())
        self._prog["u_tex"].value = 0
        self._in_frame = True

    def end_frame(self) -> UIRenderStats:
        """Restore OpenGL blend/depth-mask state after 2D UI rendering."""
        if self._in_frame:
            ctx = self._ctx
            ctx.depth_mask = True
            ctx.disable(moderngl.BLEND)
            self._in_frame = False

        self._stats.sprite_cache_size = len(self._sprite_cache)
        self._stats.text_cache_size = len(self._text_cache)
        return self._stats

    @contextmanager
    def frame(self, fb_width: int, fb_height: int) -> Iterator[UIRenderer]:
        """Context manager wrapping ``begin_frame`` and ``end_frame``."""
        self.begin_frame(fb_width, fb_height)
        try:
            yield self
        finally:
            self.end_frame()

    # --- UI2DRenderer protocol ---

    def draw_sprite(
        self,
        texture_path: str,
        x: float,
        y: float,
        w: float,
        h: float,
        tint: tuple[float, float, float, float] = (1.0, 1.0, 1.0, 1.0),
    ) -> None:
        if w <= 0.0 or h <= 0.0 or tint[3] <= 0.0:
            return
        tex = self._get_or_load_sprite(texture_path)
        self._draw_textured_quad(tex, x, y, w, h, tint)
        self._stats.sprite_draws += 1

    def draw_rect(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        color: tuple[float, float, float, float],
    ) -> None:
        if w <= 0.0 or h <= 0.0 or color[3] <= 0.0:
            return
        self._draw_textured_quad(self._white_tex, x, y, w, h, color)
        self._stats.rect_draws += 1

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
        if not text or size <= 0 or color[3] <= 0.0:
            return
        entry = self._get_or_rasterize_text(text, size, font, align, max_width)
        if entry is None:
            return
        self._draw_textured_quad(
            entry.texture,
            x + entry.offset_x,
            y + entry.offset_y,
            float(entry.width),
            float(entry.height),
            color,
        )
        self._stats.text_draws += 1

    # --- Resource management ---

    def clear_text_cache(self) -> None:
        """Release all cached text GPU textures."""
        for entry in self._text_cache.values():
            entry.texture.release()
        self._text_cache.clear()

    def release(self) -> None:
        """Release all OpenGL resources owned by this renderer (idempotent)."""
        if self._released:
            return
        self._released = True

        self.clear_text_cache()
        for tex in self._sprite_cache.values():
            tex.release()
        self._sprite_cache.clear()
        self._font_cache.clear()

        self._white_tex.release()
        self._quad_vao.release()
        self._quad_vbo.release()
        self._prog.release()

    # --- Internal helpers ---

    def _draw_textured_quad(
        self,
        tex: moderngl.Texture,
        x: float,
        y: float,
        w: float,
        h: float,
        color: tuple[float, float, float, float],
    ) -> None:
        managed_locally = not self._in_frame
        if managed_locally:
            fb_w, fb_h = self._ctx.fbo.size
            if fb_w <= 0 or fb_h <= 0:
                return
            self.begin_frame(fb_w, fb_h)

        try:
            tex.use(location=0)
            self._prog["u_rect"].value = (float(x), float(y), float(w), float(h))
            self._prog["u_color"].value = (
                float(color[0]),
                float(color[1]),
                float(color[2]),
                float(color[3]),
            )
            self._quad_vao.render(moderngl.TRIANGLES)
            self._stats.draw_calls += 1
        finally:
            if managed_locally:
                self.end_frame()

    def _get_or_load_sprite(self, texture_path: str) -> moderngl.Texture:
        resolved = resolve_asset_path(texture_path, self._asset_root)
        cached = self._sprite_cache.get(resolved)
        if cached is not None:
            return cached

        if not resolved.is_file():
            raise FileNotFoundError(f"UI sprite not found: {texture_path!r} (resolved: {resolved})")

        w, h, rgba = load_rgba_image_cpu(resolved)
        tex = self._ctx.texture((w, h), 4, rgba)
        tex.build_mipmaps()
        tex.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR)
        tex.repeat_x = False
        tex.repeat_y = False
        self._sprite_cache[resolved] = tex
        return tex

    def _get_or_rasterize_text(
        self,
        text: str,
        size: int,
        font: FontRole,
        align: TextAlign,
        max_width: float | None,
    ) -> _CachedTextTexture | None:
        norm_max_w = None if (max_width is None or max_width <= 0.0) else round(float(max_width), 1)
        key = (text, int(size), font, align, norm_max_w)
        cached = self._text_cache.get(key)
        if cached is not None:
            self._text_cache.move_to_end(key)
            return cached

        raster = rasterize_text_cpu(
            text,
            size,
            font=font,
            align=align,
            max_width=norm_max_w,
            font_cache=self._font_cache,
        )
        if raster is None:
            return None

        tex = self._ctx.texture((raster.width, raster.height), 4, raster.rgba_bytes)
        tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
        tex.repeat_x = False
        tex.repeat_y = False

        entry = _CachedTextTexture(
            texture=tex,
            width=raster.width,
            height=raster.height,
            offset_x=raster.offset_x,
            offset_y=raster.offset_y,
        )
        self._text_cache[key] = entry
        while len(self._text_cache) > self._max_text_cache:
            _, evicted = self._text_cache.popitem(last=False)
            evicted.texture.release()
        return entry
