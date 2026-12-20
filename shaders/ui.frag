#version 330 core

// 2D UI quad fragment shader for sprites, solid rects (1x1 white texture),
// and Pillow-rasterized white-alpha text textures multiplied by u_color.

in vec2 v_uv;

uniform sampler2D u_tex;
uniform vec4 u_color;  // RGBA tint/color multiplier in sRGB [0, 1]

out vec4 out_color;

void main() {
    vec4 tex = texture(u_tex, v_uv);
    vec4 final_color = tex * u_color;
    if (final_color.a <= 0.001) {
        discard;
    }
    out_color = final_color;
}
