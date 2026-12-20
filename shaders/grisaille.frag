#version 330 core

// Grisaille foundation fragment shader (shared by static grisaille.vert and Phase 4a skinned.vert).
//
// Pipeline stages:
//   1. Base albedo / alpha decode (linear space) + MASK alpha discard.
//   2. Flat geometric normal (preserves low-poly facets).
//   3. Grisaille state & color rules:
//        - state 0 (SKETCH)  : graphite pencil-on-parchment with cross-hatching & crease outlines
//        - state 1 (GREY)    : desaturated grisaille (or world level_saturation blend 0 -> 1)
//        - state 2 (PAINTED) : paint_mode='tint' (luminance * u_paint_color) or 'reveal' (full texture)
//   4. Simple constant hemisphere + directional shading (no dynamic lights / normal mapping yet).
//   5. Soft highlight rolloff and linear -> sRGB output.

in vec3 v_world_pos;
in vec3 v_normal;
in vec2 v_uv;
in vec3 v_color;

uniform vec3 u_camera_pos;

// Material properties (from glTF CPUMaterial)
uniform vec4 u_base_color_factor;
uniform vec3 u_emissive_color;
uniform float u_alpha_cutoff;
uniform int u_has_base_color_tex;
uniform int u_has_emissive_tex;
uniform sampler2D u_base_color_tex;
uniform sampler2D u_emissive_tex;

// Grisaille object state & level closure saturation
uniform int u_object_state;          // 0 = SKETCH, 1 = GREY, 2 = PAINTED
uniform vec3 u_paint_color;          // Linear RGB for Color.YELLOW..VIOLET
uniform int u_apply_paint_tint;      // 1 = node paint_mode == 'tint', 0 = 'reveal' / native colour source
uniform float u_paint_emissive;      // Extra self-illumination when painted (windows, sun, stars)
uniform int u_is_color_interactive;  // 1 = interactive color_source/paintable (strict grey when drained)
uniform int u_preserve_color;        // 1 = keep color even in GREY (L3 reflections, cracks, characters)
uniform float u_level_saturation;    // 0.0 = grisaille, 1.0 = full painting closure

out vec4 out_color;

// ---------------------------------------------------------------------------
// Color-space helpers
// ---------------------------------------------------------------------------

vec3 srgb_to_linear(vec3 c) {
    return pow(max(c, vec3(0.0)), vec3(2.2));
}

vec3 linear_to_srgb(vec3 c) {
    return pow(max(c, vec3(0.0)), vec3(1.0 / 2.2));
}

float luminance(vec3 c) {
    return dot(c, vec3(0.2126, 0.7152, 0.0722));
}

vec3 adjust_saturation(vec3 c, float sat) {
    float l = luminance(c);
    return max(mix(vec3(l), c, sat), vec3(0.0));
}

// ---------------------------------------------------------------------------
// Stylized pencil-sketch shading (ObjectState.SKETCH)
// ---------------------------------------------------------------------------

vec3 shade_pencil_sketch(vec3 base_albedo, vec3 diffuse_accum, vec3 geom_n, vec3 view_dir) {
    // Preserve greyscale sketch texture detail while lifting dark values onto parchment paper.
    float tex_tone = clamp(pow(max(luminance(base_albedo), 0.001), 0.45), 0.25, 1.0);
    float light_tone = clamp(luminance(diffuse_accum) * 1.15 + 0.15, 0.0, 1.0);
    float value = clamp(tex_tone * light_tone, 0.0, 1.0);

    // Fine screen-space diagonal graphite hatching in mid- and deep shadows.
    float diag1 = sin((gl_FragCoord.x + gl_FragCoord.y) * 1.15);
    float diag2 = sin((gl_FragCoord.x - gl_FragCoord.y) * 1.15);
    float hatch1 = smoothstep(-0.20, 0.35, diag1);
    float hatch2 = smoothstep(-0.20, 0.35, diag2);

    float ink = 1.0;
    ink *= mix(mix(0.62, 1.0, hatch1), 1.0, smoothstep(0.20, 0.58, value));
    ink *= mix(mix(0.66, 1.0, hatch2), 1.0, smoothstep(0.06, 0.30, value));

    // Silhouette grazing rim + flat-shaded low-poly facet crease ink via fwidth(geom_n).
    float ndotv = abs(dot(geom_n, view_dir));
    float rim_outline = 1.0 - smoothstep(0.18, 0.48, ndotv);
    float crease = clamp(length(fwidth(geom_n)) * 1.60, 0.0, 1.0);
    float edge_dark = clamp(max(rim_outline * 0.80, crease * 0.90), 0.0, 0.92);

    vec3 paper_col = vec3(0.56, 0.54, 0.49);
    vec3 graphite_col = vec3(0.045, 0.045, 0.052);
    float paper_factor = clamp(ink * (0.55 + 0.45 * value) * (1.0 - edge_dark), 0.0, 1.0);
    return mix(graphite_col, paper_col, paper_factor);
}

// ---------------------------------------------------------------------------
// Main
// ---------------------------------------------------------------------------

void main() {
    // 1. Sample albedo & alpha in linear space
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

    vec3 emissive = u_emissive_color;
    if (u_has_emissive_tex != 0) {
        emissive *= srgb_to_linear(texture(u_emissive_tex, v_uv).rgb);
    }

    // 2. Geometric flat normal
    vec3 geom_n = length(v_normal) > 1e-6 ? normalize(v_normal) : vec3(0.0, 1.0, 0.0);
    if (!gl_FrontFacing) {
        geom_n = -geom_n;
    }

    vec3 view_dir = normalize(u_camera_pos - v_world_pos);
    float closure_t = clamp(u_level_saturation, 0.0, 1.0);

    // 3. Apply Grisaille state rules to albedo & emissive
    if (u_object_state == 2) {
        // PAINTED: paint_mode='tint' multiplies greyscale luminance by u_paint_color;
        // paint_mode='reveal' (and colour sources) show their own texture in full colour.
        if (u_apply_paint_tint != 0) {
            float luma = luminance(albedo);
            float detail = clamp(pow(max(luma, 0.001), 0.55) * 1.15, 0.16, 1.35);
            albedo = u_paint_color * detail;
            emissive += u_paint_color * (u_paint_emissive * detail);
        } else {
            albedo = adjust_saturation(albedo, 1.12);
        }
    } else if (u_object_state == 1) {
        // GREY: either preserved-color world clue, drained interactive object, or grisaille world.
        if (u_preserve_color == 0) {
            if (u_is_color_interactive != 0) {
                emissive = vec3(0.0);
                albedo = adjust_saturation(albedo, closure_t);
            } else {
                float env_sat = mix(0.08, 1.15, closure_t);
                albedo = adjust_saturation(albedo, env_sat);
                // Subtle cool-shadow / warm-stone grisaille toning at saturation 0 -> 1.
                float l = luminance(albedo);
                vec3 grisaille_tint = mix(
                    vec3(0.92, 0.93, 1.04),
                    vec3(1.04, 1.01, 0.96),
                    smoothstep(0.05, 0.45, l)
                );
                albedo *= mix(grisaille_tint, vec3(1.0), closure_t);
            }
        }
    } else {
        // SKETCH: emissive off; stylized pencil rendering is applied below.
        emissive = vec3(0.0);
    }

    // 4. Simple constant hemisphere + directional shading so low-poly facets stay readable
    vec3 key_dir = normalize(vec3(0.42, 0.84, 0.34));
    float ndotl = max(dot(geom_n, key_dir), 0.0);
    vec3 ambient = mix(vec3(0.18, 0.19, 0.21), vec3(0.38, 0.41, 0.46), geom_n.y * 0.5 + 0.5);
    vec3 diffuse_accum = ambient + vec3(0.68, 0.67, 0.65) * ndotl;

    vec3 lit;
    if (u_object_state == 0) {
        lit = shade_pencil_sketch(albedo, diffuse_accum, geom_n, view_dir);
    } else {
        lit = albedo * diffuse_accum + emissive;
    }

    // 5. Soft highlight rolloff and linear -> sRGB encode
    vec3 mapped = lit / (lit + vec3(1.0));
    vec3 scene_lin = clamp(mapped * 1.35, 0.0, 1.0);
    vec3 srgb = linear_to_srgb(scene_lin);
    out_color = vec4(srgb, alpha);
}
