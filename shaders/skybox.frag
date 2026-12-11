#version 330 core

// Cubemap skybox fragment shader.
// Matches grisaille.frag's level_saturation curve and darkness_fog_density blackout
// so map-edge fog blends seamlessly into the skybox horizon.

in vec3 v_dir;

uniform samplerCube u_skybox;
uniform float u_level_saturation;
uniform float u_darkness_fog_density;

out vec4 out_color;

vec3 srgb_to_linear(vec3 c) {
    return pow(max(c, vec3(0.0)), vec3(2.2));
}

vec3 linear_to_srgb(vec3 c) {
    return pow(max(c, vec3(0.0)), vec3(1.0 / 2.2));
}

vec3 adjust_saturation(vec3 c, float sat) {
    float l = dot(c, vec3(0.2126, 0.7152, 0.0722));
    return max(mix(vec3(l), c, sat), vec3(0.0));
}

void main() {
    vec3 sky_srgb = texture(u_skybox, normalize(v_dir)).rgb;
    vec3 sky_lin = srgb_to_linear(sky_srgb);

    // Subtle desaturation in grisaille mode (0.0) warming to full sky color on closure (1.0).
    float closure_t = clamp(u_level_saturation, 0.0, 1.0);
    float sky_sat = mix(0.20, 1.05, closure_t);
    sky_lin = adjust_saturation(sky_lin, sky_sat);

    // Darken the sky perceptually into pitch black as Lucienne nears an active darkness zone.
    vec3 sky_out = linear_to_srgb(clamp(sky_lin, 0.0, 1.0));
    float dark_t = clamp(u_darkness_fog_density, 0.0, 1.0);
    sky_out *= (1.0 - smoothstep(0.0, 1.0, dark_t) * 0.98);

    out_color = vec4(sky_out, 1.0);
}
