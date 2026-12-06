#version 330 core

// Basic PBR-albedo + Blinn-Phong hemisphere/directional fragment shader.
// Shading runs in linear space and converts to sRGB on output so textured and
// untextured glTF materials match Blender's tonal balance.
in vec3 v_world_pos;
in vec3 v_normal;
in vec2 v_uv;
in vec3 v_color;

uniform vec3 u_camera_pos;
uniform vec4 u_base_color_factor;
uniform vec3 u_emissive_color;
uniform float u_roughness;
uniform float u_alpha_cutoff;
uniform int u_has_base_color_tex;
uniform int u_has_emissive_tex;
uniform sampler2D u_base_color_tex;
uniform sampler2D u_emissive_tex;

out vec4 out_color;

vec3 srgb_to_linear(vec3 c) {
    return pow(max(c, vec3(0.0)), vec3(2.2));
}

vec3 linear_to_srgb(vec3 c) {
    return pow(max(c, vec3(0.0)), vec3(1.0 / 2.2));
}

void main() {
    vec4 tex_sample = vec4(1.0);
    if (u_has_base_color_tex != 0) {
        tex_sample = texture(u_base_color_tex, v_uv);
        tex_sample.rgb = srgb_to_linear(tex_sample.rgb);
    }

    vec3 albedo = u_base_color_factor.rgb * tex_sample.rgb * v_color;
    float alpha = u_base_color_factor.a * tex_sample.a;

    if (u_alpha_cutoff >= 0.0 && alpha < u_alpha_cutoff) {
        discard;
    }

    vec3 n = length(v_normal) > 1e-6 ? normalize(v_normal) : vec3(0.0, 1.0, 0.0);
    if (!gl_FrontFacing) {
        n = -n;
    }

    vec3 view_dir = normalize(u_camera_pos - v_world_pos);
    vec3 key_dir = normalize(vec3(0.45, 0.82, 0.36));
    vec3 fill_dir = normalize(vec3(-0.60, 0.35, -0.55));
    vec3 half_vec = normalize(key_dir + view_dir);

    float rough = clamp(u_roughness, 0.05, 1.0);
    float shininess = mix(96.0, 8.0, rough);
    float spec_strength = mix(0.28, 0.04, rough);

    float diff_key = max(dot(n, key_dir), 0.0);
    float diff_fill = max(dot(n, fill_dir), 0.0) * 0.28;
    float spec = pow(max(dot(n, half_vec), 0.0), shininess) * spec_strength;

    vec3 sky_col = vec3(0.24, 0.28, 0.36);
    vec3 ground_col = vec3(0.11, 0.11, 0.12);
    vec3 ambient = mix(ground_col, sky_col, n.y * 0.5 + 0.5);

    vec3 lit = albedo * (ambient + vec3(0.95, 0.92, 0.86) * diff_key + vec3(0.62, 0.72, 0.88) * diff_fill);
    lit += vec3(spec);

    vec3 emissive = u_emissive_color;
    if (u_has_emissive_tex != 0) {
        emissive *= srgb_to_linear(texture(u_emissive_tex, v_uv).rgb);
    }
    lit += emissive;

    // Gentle highlight compression so emissiveStrength > 1 doesn't clip harshly.
    vec3 mapped = lit / (lit + vec3(1.0));
    vec3 srgb = linear_to_srgb(clamp(mapped * 1.35, 0.0, 1.0));

    out_color = vec4(srgb, alpha);
}
