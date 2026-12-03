"""Grisaille entry point — Stage 0 minimal GLFW + ModernGL 3.3 Core window."""

from __future__ import annotations

import glfw
import moderngl

WINDOW_WIDTH = 1280
WINDOW_HEIGHT = 720
WINDOW_TITLE = "Grisaille"


def main() -> None:
    if not glfw.init():
        raise RuntimeError("Failed to initialize GLFW")

    try:
        glfw.window_hint(glfw.CONTEXT_VERSION_MAJOR, 3)
        glfw.window_hint(glfw.CONTEXT_VERSION_MINOR, 3)
        glfw.window_hint(glfw.OPENGL_PROFILE, glfw.OPENGL_CORE_PROFILE)
        glfw.window_hint(glfw.OPENGL_FORWARD_COMPAT, True)

        window = glfw.create_window(WINDOW_WIDTH, WINDOW_HEIGHT, WINDOW_TITLE, None, None)
        if window is None:
            raise RuntimeError("Failed to create GLFW window (OpenGL 3.3 Core required)")

        glfw.make_context_current(window)
        glfw.swap_interval(1)

        ctx = moderngl.create_context()

        while not glfw.window_should_close(window):
            if glfw.get_key(window, glfw.KEY_ESCAPE) == glfw.PRESS:
                glfw.set_window_should_close(window, True)

            fb_w, fb_h = glfw.get_framebuffer_size(window)
            ctx.viewport = (0, 0, fb_w, fb_h)
            ctx.clear(0.11, 0.12, 0.14, 1.0)

            glfw.swap_buffers(window)
            glfw.poll_events()

        ctx.release()
    finally:
        glfw.terminate()


if __name__ == "__main__":
    main()
