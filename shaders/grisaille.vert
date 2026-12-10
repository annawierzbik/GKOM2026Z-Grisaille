#version 330 core

// Grisaille static mesh vertex shader.
// Preserves split flat-shaded normals and forwards world position, normal, UV
// (with optional scroll/frame animation offset) and vertex color to grisaille.frag.
// Note: Phase 4a's skinned.vert uses the exact same output interface so it shares grisaille.frag.

layout(location = 0) in vec3 in_position;
layout(location = 1) in vec3 in_normal;
layout(location = 2) in vec2 in_uv;
layout(location = 3) in vec3 in_color;

uniform mat4 u_model;
uniform mat4 u_view;
uniform mat4 u_proj;
uniform vec2 u_uv_offset;

out vec3 v_world_pos;
out vec3 v_normal;
out vec2 v_uv;
out vec3 v_color;

void main() {
    vec4 world_pos = u_model * vec4(in_position, 1.0);
    v_world_pos = world_pos.xyz;
    v_normal = transpose(inverse(mat3(u_model))) * in_normal;
    v_uv = in_uv + u_uv_offset;
    v_color = in_color;
    gl_Position = u_proj * u_view * world_pos;
}
