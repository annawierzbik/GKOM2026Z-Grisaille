#version 330 core

// Camera-facing 3D billboard vertex shader (used for UI/highlight_ring.png).
// Extracts camera right/up basis vectors directly from u_view and applies
// gentle rotation + size scaling around u_billboard_center.

layout(location = 0) in vec2 in_quad_pos;  // Centered quad corners in [-0.5, +0.5]^2
layout(location = 1) in vec2 in_uv;        // Top-down UVs in [0, 1]^2

uniform mat4 u_view;
uniform mat4 u_proj;
uniform vec3 u_billboard_center;
uniform float u_size;
uniform float u_rotation;

out vec2 v_uv;
out vec3 v_world_pos;

void main() {
    vec3 cam_right = vec3(u_view[0][0], u_view[1][0], u_view[2][0]);
    vec3 cam_up = vec3(u_view[0][1], u_view[1][1], u_view[2][1]);

    float c = cos(u_rotation);
    float s = sin(u_rotation);
    vec2 rotated = vec2(
        in_quad_pos.x * c - in_quad_pos.y * s,
        in_quad_pos.x * s + in_quad_pos.y * c
    ) * u_size;

    vec3 world_pos = u_billboard_center + cam_right * rotated.x + cam_up * rotated.y;
    v_world_pos = world_pos;
    v_uv = in_uv;
    gl_Position = u_proj * u_view * vec4(world_pos, 1.0);
}
