#version 330 core

// Inverted-hull glow vertex shader for *_glow colour-source shells.
// Authored *_glow meshes from Blender are already expanded and inverted inward,
// so they render with u_extrude = 0.0 and back-face culling.
// Objects without a *_glow mesh can still display an outline via normal extrusion
// (u_extrude > 0.0) paired with front-face culling.

layout(location = 0) in vec3 in_position;
layout(location = 1) in vec3 in_normal;

uniform mat4 u_model;
uniform mat4 u_view;
uniform mat4 u_proj;
uniform float u_extrude;

out vec3 v_world_pos;
out vec3 v_normal;

void main() {
    vec3 local_pos = in_position + in_normal * u_extrude;
    vec4 world_pos = u_model * vec4(local_pos, 1.0);
    v_world_pos = world_pos.xyz;
    v_normal = transpose(inverse(mat3(u_model))) * in_normal;
    gl_Position = u_proj * u_view * world_pos;
}
