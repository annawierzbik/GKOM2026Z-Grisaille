#version 330 core

// Cubemap skybox vertex shader.
// Strips camera translation from u_view and writes clip_pos.xyww so depth is always 1.0
// (drawn with GL_LEQUAL after opaque geometry for early-Z culling).

layout(location = 0) in vec3 in_position;

uniform mat4 u_view;
uniform mat4 u_proj;

out vec3 v_dir;

void main() {
    v_dir = in_position;
    mat4 view_no_trans = mat4(mat3(u_view));
    vec4 clip_pos = u_proj * view_no_trans * vec4(in_position, 1.0);
    gl_Position = clip_pos.xyww;
}
