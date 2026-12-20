#version 330 core

// Grisaille GPU skeletal skinning vertex shader.
// Performs Linear Blend Skinning (LBS) over up to 4 bone influences per vertex
// using u_bones[100] and outputs the exact same varyings as grisaille.vert so
// skinned characters share grisaille.frag without modification.

const int MAX_BONES = 100;

layout(location = 0) in vec3 in_position;
layout(location = 1) in vec3 in_normal;
layout(location = 2) in vec2 in_uv;
layout(location = 3) in vec3 in_color;
layout(location = 4) in ivec4 in_joints;
layout(location = 5) in vec4 in_weights;

uniform mat4 u_model;
uniform mat4 u_view;
uniform mat4 u_proj;
uniform vec2 u_uv_offset;
uniform mat4 u_bones[MAX_BONES];

out vec3 v_world_pos;
out vec3 v_normal;
out vec2 v_uv;
out vec3 v_color;

void main() {
    ivec4 j = clamp(in_joints, ivec4(0), ivec4(MAX_BONES - 1));
    float w_sum = in_weights.x + in_weights.y + in_weights.z + in_weights.w;

    mat4 skin_mat = mat4(1.0);
    if (w_sum > 1e-5) {
        vec4 w = in_weights / w_sum;
        skin_mat =
            u_bones[j.x] * w.x +
            u_bones[j.y] * w.y +
            u_bones[j.z] * w.z +
            u_bones[j.w] * w.w;
    }

    mat4 world_skin = u_model * skin_mat;
    vec4 world_pos = world_skin * vec4(in_position, 1.0);

    mat3 normal_basis = mat3(world_skin);
    vec3 world_normal = abs(determinant(normal_basis)) > 1e-6
        ? transpose(inverse(normal_basis)) * in_normal
        : normal_basis * in_normal;

    v_world_pos = world_pos.xyz;
    v_normal = world_normal;
    v_uv = in_uv + u_uv_offset;
    v_color = in_color;
    gl_Position = u_proj * u_view * world_pos;
}
