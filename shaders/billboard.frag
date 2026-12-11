#version 330 core

// Camera-facing 3D billboard fragment shader for UI/highlight_ring.png.
// Applies a soft warm tint & pulse alpha while remaining legible even in dim zones.

in vec2 v_uv;
in vec3 v_world_pos;

uniform sampler2D u_billboard_tex;
uniform vec4 u_tint;                  // rgb = sRGB tint, a = opacity (includes pulse)
uniform vec3 u_camera_pos;
uniform float u_darkness_fog_density;

out vec4 out_color;

void main() {
    vec4 tex = texture(u_billboard_tex, v_uv);
    float alpha = tex.a * u_tint.a;
    if (alpha < 0.01) {
        discard;
    }

    vec3 rgb = tex.rgb * u_tint.rgb;

    // Slightly dim distant highlight rings in deep darkness while keeping close targets readable.
    float dark_t = clamp(u_darkness_fog_density, 0.0, 1.0);
    if (dark_t > 0.001) {
        float cam_dist = length(u_camera_pos - v_world_pos);
        float dark_fade = clamp((1.0 - exp(-cam_dist * 0.16)) * dark_t * 0.75, 0.0, 0.80);
        rgb *= (1.0 - dark_fade);
        alpha *= (1.0 - dark_fade * 0.5);
    }

    out_color = vec4(clamp(rgb, 0.0, 1.0), clamp(alpha, 0.0, 1.0));
}
