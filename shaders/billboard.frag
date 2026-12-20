#version 330 core

// Camera-facing 3D billboard fragment shader for UI/highlight_ring.png.

in vec2 v_uv;

uniform sampler2D u_billboard_tex;
uniform vec4 u_tint;  // rgb = sRGB tint, a = opacity (includes pulse)

out vec4 out_color;

void main() {
    vec4 tex = texture(u_billboard_tex, v_uv);
    float alpha = tex.a * u_tint.a;
    if (alpha < 0.01) {
        discard;
    }

    vec3 rgb = tex.rgb * u_tint.rgb;
    out_color = vec4(clamp(rgb, 0.0, 1.0), clamp(alpha, 0.0, 1.0));
}
