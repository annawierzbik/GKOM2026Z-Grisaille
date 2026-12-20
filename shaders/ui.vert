#version 330 core

// 2D UI quad vertex shader in virtual 1920x1080 space (top-left origin).
// Maps unit quad corners [0, 1]^2 to virtual rectangle (x, y, w, h) and
// projects into framebuffer NDC using an aspect-preserving 16:9 ortho matrix.

layout(location = 0) in vec2 in_pos;  // Unit quad corners in [0, 1]^2
layout(location = 1) in vec2 in_uv;   // Top-down UVs in [0, 1]^2

uniform mat4 u_proj;
uniform vec4 u_rect;  // (x, y, w, h) in virtual 1920x1080 coordinates

out vec2 v_uv;

void main() {
    vec2 virtual_pos = u_rect.xy + in_pos * u_rect.zw;
    v_uv = in_uv;
    gl_Position = u_proj * vec4(virtual_pos, 0.0, 1.0);
}
