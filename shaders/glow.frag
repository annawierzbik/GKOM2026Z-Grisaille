#version 330 core

// Inverted-hull glow fragment shader for colour sources (*_glow).
// Produces a soft breathing emissive rim matching Blender's glow_source aesthetic,
// gently attenuated by distance fog and darkness-zone blackout.

in vec3 v_world_pos;
in vec3 v_normal;

uniform vec3 u_camera_pos;
uniform vec3 u_glow_color;           // Base sRGB aura color (warm cream-gold, subtly tinted by source color)
uniform float u_time;
uniform float u_pulse_phase;         // Per-object phase offset so nearby sources pulse organically
uniform float u_fog_start;
uniform float u_fog_end;
uniform float u_fog_max_opacity;
uniform float u_darkness_fog_density;

out vec4 out_color;

void main() {
    float pulse = 0.84 + 0.16 * sin(u_time * 2.6 + u_pulse_phase);

    // Subtle edge softness based on view angle against the inverted shell normal.
    vec3 n = length(v_normal) > 1e-6 ? normalize(v_normal) : vec3(0.0, 1.0, 0.0);
    vec3 view_dir = normalize(u_camera_pos - v_world_pos);
    float facing = abs(dot(n, view_dir));
    float core = mix(0.75, 1.0, smoothstep(0.0, 0.6, facing));

    vec3 rgb = clamp(u_glow_color * (0.95 + 0.15 * pulse), 0.0, 1.0);
    float alpha = clamp(0.86 * pulse * core, 0.0, 1.0);

    float cam_dist = length(u_camera_pos - v_world_pos);

    // Gently soften distant glows in edge mist without erasing nearby beacons.
    if (u_fog_max_opacity > 0.001 && u_fog_end > u_fog_start) {
        float dist_t = clamp((cam_dist - u_fog_start) / (u_fog_end - u_fog_start), 0.0, 1.0);
        float fog_fade = dist_t * dist_t * u_fog_max_opacity * 0.55;
        alpha *= (1.0 - fog_fade);
    }

    // Dim glows in active darkness zones so distant halos fade into the black mist.
    float dark_t = clamp(u_darkness_fog_density, 0.0, 1.0);
    if (dark_t > 0.001) {
        float dark_k = mix(0.04, 0.28, dark_t * dark_t);
        float dark_fade = clamp((1.0 - exp(-cam_dist * dark_k)) * dark_t, 0.0, 0.95);
        rgb *= (1.0 - dark_fade);
        alpha *= (1.0 - dark_fade * 0.85);
    }

    out_color = vec4(rgb, alpha);
}
