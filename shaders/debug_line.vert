#version 330 core

// Reusable colored-line vertex shader (ground grid, axes, COL_* / TRIGGER_* debug wireframes).
layout(location = 0) in vec3 in_position;
layout(location = 1) in vec3 in_color;

uniform mat4 u_model;
uniform mat4 u_view;
uniform mat4 u_proj;

out vec3 v_color;

void main() {
    v_color = in_color;
    gl_Position = u_proj * u_view * u_model * vec4(in_position, 1.0);
}
