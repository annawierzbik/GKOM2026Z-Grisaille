#version 330 core

// Grisaille master fragment shader (shared by static grisaille.vert and Phase 4a skinned.vert).
//
// Pipeline stages:
//   1. Base albedo / alpha decode (linear space) + MASK alpha discard.
//   2. Optional tangent-space Normal Mapping via screen-space cotangent frame (dFdx/dFdy).
//   3. Grisaille state & color rules:
//        - state 0 (SKETCH)  : graphite pencil-on-parchment with cross-hatching & crease outlines
//        - state 1 (GREY)    : desaturated grisaille (or world level_saturation blend 0 -> 1)
//        - state 2 (PAINTED) : paint_mode='tint' (luminance * u_paint_color) or 'reveal' (full texture)
//   4. Multi-light Blinn-Phong (base hemisphere + directional fill + up to MAX_LIGHTS dynamic lights).
//   5. Soft highlight rolloff, map-edge atmospheric fog, darkness-zone black fog, and linear -> sRGB.

#define MAX_LIGHTS 24

in vec3 v_world_pos;
in vec3 v_normal;
in vec2 v_uv;
in vec3 v_color;

uniform vec3 u_camera_pos;

// Material properties (from glTF CPUMaterial)
uniform vec4 u_base_color_factor;
uniform vec3 u_emissive_color;
uniform float u_roughness;
uniform float u_alpha_cutoff;
uniform float u_normal_scale;
uniform int u_has_base_color_tex;
uniform int u_has_emissive_tex;
uniform int u_has_normal_tex;
uniform int u_normal_mapping_enabled;
uniform sampler2D u_base_color_tex;
uniform sampler2D u_emissive_tex;
uniform sampler2D u_normal_tex;

// Grisaille object state & level closure saturation
uniform int u_object_state;          // 0 = SKETCH, 1 = GREY, 2 = PAINTED
uniform vec3 u_paint_color;          // Linear RGB for Color.YELLOW..VIOLET
uniform int u_apply_paint_tint;      // 1 = node paint_mode == 'tint', 0 = 'reveal' / native colour source
uniform float u_paint_emissive;      // Extra self-illumination when painted (windows, sun, stars)
uniform int u_is_color_interactive;  // 1 = interactive color_source/paintable (strict grey when drained)
uniform int u_preserve_color;        // 1 = keep color even in GREY (L3 reflections, cracks, characters)
uniform float u_level_saturation;    // 0.0 = grisaille, 1.0 = full painting closure

// Base environment lighting + dynamic LevelScene.lights
uniform vec3 u_ambient_sky;
uniform vec3 u_ambient_ground;
uniform vec3 u_dir_light_dir;
uniform vec3 u_dir_light_color;
uniform int u_num_lights;
uniform vec4 u_light_pos_radius[MAX_LIGHTS];       // xyz = world position, w = attenuation radius
uniform vec4 u_light_color_intensity[MAX_LIGHTS];  // rgb = linear color, w = intensity

// Atmospheric map-edge fog & darkness-zone black fog
uniform vec3 u_fog_color;            // Horizon sRGB color matching the level's skybox
uniform float u_fog_start;           // Distance (m) where edge haze starts
uniform float u_fog_end;             // Distance (m) where edge haze reaches u_fog_max_opacity
uniform float u_fog_max_opacity;     // Max edge fog blend (0.0 disables edge fog)
uniform float u_darkness_fog_density;// 0.0..1.0 black fog boosted near active COL_darkness_* zones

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
// Cotangent-frame Normal Mapping (Schuler 2013, no vertex TANGENT required)
// ---------------------------------------------------------------------------

vec3 perturb_normal(vec3 geom_n, vec3 world_pos, vec2 uv) {
    vec2 duv1 = dFdx(uv);
    vec2 duv2 = dFdy(uv);
    if (dot(duv1, duv1) + dot(duv2, duv2) < 1e-10) {
        return geom_n;
    }

    vec3 dp1 = dFdx(world_pos);
    vec3 dp2 = dFdy(world_pos);
    vec3 dp2perp = cross(dp2, geom_n);
    vec3 dp1perp = cross(geom_n, dp1);

    vec3 tangent = dp2perp * duv1.x + dp1perp * duv2.x;
    vec3 bitangent = dp2perp * duv1.y + dp1perp * duv2.y;
    float max_len2 = max(dot(tangent, tangent), dot(bitangent, bitangent));
    if (max_len2 <= 1e-12) {
        return geom_n;
    }

    float invmax = inversesqrt(max_len2);
    mat3 tbn = mat3(tangent * invmax, bitangent * invmax, geom_n);

    vec3 map_n = texture(u_normal_tex, uv).xyz * 2.0 - 1.0;
    map_n.xy *= u_normal_scale;
    return normalize(tbn * map_n);
}

// ---------------------------------------------------------------------------
// Multi-light Blinn-Phong lighting
// ---------------------------------------------------------------------------

void evaluate_lighting(
    vec3 n,
    vec3 view_dir,
    float roughness,
    float closure_t,
    out vec3 diffuse_out,
    out vec3 spec_out
) {
    float rough = clamp(roughness, 0.08, 1.0);
    float shininess = mix(96.0, 8.0, rough);
    float spec_strength = mix(0.28, 0.04, rough);

    // Hemisphere ambient warms subtly as the painting comes back to color on level closure.
    vec3 sky_col = mix(u_ambient_sky, u_ambient_sky * vec3(1.12, 1.06, 0.96) + vec3(0.05, 0.04, 0.02), closure_t);
    vec3 ground_col = mix(u_ambient_ground, u_ambient_ground * 1.15, closure_t);
    diffuse_out = mix(ground_col, sky_col, n.y * 0.5 + 0.5);
    spec_out = vec3(0.0);

    // Subtle base directional fill keeps flat-shaded facets readable even far from local lamps.
    vec3 d_dir = normalize(u_dir_light_dir);
    float d_ndotl = max(dot(n, d_dir), 0.0);
    vec3 d_half = normalize(d_dir + view_dir);
    float d_spec = pow(max(dot(n, d_half), 0.0), shininess) * spec_strength * smoothstep(0.0, 0.08, d_ndotl);
    diffuse_out += u_dir_light_color * d_ndotl;
    spec_out += u_dir_light_color * (d_spec * 0.45);

    // Dynamic lights from LevelScene.lights with smooth scale-invariant windowed falloff.
    int count = min(u_num_lights, MAX_LIGHTS);
    for (int i = 0; i < count; ++i) {
        vec3 l_pos = u_light_pos_radius[i].xyz;
        float l_radius = u_light_pos_radius[i].w;
        vec3 l_color = u_light_color_intensity[i].rgb;
        float l_intensity = u_light_color_intensity[i].w;

        vec3 to_light = l_pos - v_world_pos;
        float dist = length(to_light);
        if (dist >= l_radius || l_intensity <= 0.0) {
            continue;
        }

        vec3 l_dir = dist > 1e-5 ? (to_light / dist) : vec3(0.0, 1.0, 0.0);
        float u = dist / max(l_radius, 0.001);
        float edge = 1.0 - u * u;
        float atten = (edge * edge) / (1.0 + 3.0 * u * u);
        float radiance = l_intensity * atten;

        float ndotl = max(dot(n, l_dir), 0.0);
        vec3 half_vec = normalize(l_dir + view_dir);
        float spec = pow(max(dot(n, half_vec), 0.0), shininess) * spec_strength * smoothstep(0.0, 0.08, ndotl);

        diffuse_out += l_color * (ndotl * radiance * 1.45);
        spec_out += l_color * (spec * radiance);
    }
}

// ---------------------------------------------------------------------------
// Stylized pencil-sketch shading (ObjectState.SKETCH)
// ---------------------------------------------------------------------------

vec3 shade_pencil_sketch(vec3 base_albedo, vec3 diffuse_accum, vec3 geom_n, vec3 view_dir) {
    // Preserve greyscale sketch texture detail while lifting dark values onto parchment paper.
    float tex_tone = clamp(pow(max(luminance(base_albedo), 0.001), 0.45), 0.25, 1.0);
    float light_tone = clamp(luminance(diffuse_accum) * 1.35 + 0.18, 0.0, 1.0);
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

    // Subtle warm/cool tint from nearby lamps so torches gently tint sketched objects.
    float diff_luma = luminance(diffuse_accum);
    vec3 light_tint = mix(vec3(1.0), clamp(diffuse_accum / max(diff_luma, 0.05), 0.75, 1.35), 0.35);
    return mix(graphite_col, paper_col * light_tint, paper_factor);
}

// ---------------------------------------------------------------------------
// Distance edge fog & black darkness-zone fog
// ---------------------------------------------------------------------------

vec3 apply_edge_fog(vec3 scene_lin, vec3 emissive, float closure_t) {
    // Atmospheric distance / map-edge fog blending seamlessly into the skybox horizon.
    if (u_fog_max_opacity <= 0.001 || u_fog_end <= u_fog_start) {
        return scene_lin;
    }

    float cam_dist = length(u_camera_pos - v_world_pos);
    float dist_t = clamp((cam_dist - u_fog_start) / (u_fog_end - u_fog_start), 0.0, 1.0);
    float fog_f = dist_t * dist_t * (3.0 - 2.0 * dist_t) * u_fog_max_opacity;

    // Keep high sky landmarks (L1_sun, L3_moon, F_moon/stars/vortices) legible above the haze.
    float height_clear = smoothstep(10.0, 30.0, v_world_pos.y) * 0.65;
    fog_f *= (1.0 - height_clear);

    // Bright emissives (lanterns, cracks, moon) shine gently through atmospheric mist.
    float emis_punch = clamp(luminance(emissive) * 0.35, 0.0, 0.55);
    fog_f *= (1.0 - emis_punch);

    // Match skybox.frag's saturation curve so fogged edges melt into the horizon without a seam.
    vec3 fog_lin = adjust_saturation(srgb_to_linear(u_fog_color), mix(0.20, 1.05, closure_t));
    return mix(scene_lin, fog_lin, clamp(fog_f, 0.0, 1.0));
}

vec3 apply_darkness_fog(vec3 srgb) {
    // Perceptual black darkness-zone fog driven by LevelScene.darkness_fog_density (0..1).
    float dark_t = clamp(u_darkness_fog_density, 0.0, 1.0);
    if (dark_t <= 0.001) {
        return srgb;
    }

    float cam_dist = length(u_camera_pos - v_world_pos);
    float dark_k = mix(0.04, 0.30, dark_t * dark_t);
    float exp_dark = (1.0 - exp(-cam_dist * dark_k)) * dark_t;
    float close_veil = dark_t * 0.30 * smoothstep(1.0, 7.0, cam_dist);
    float dark_factor = clamp(max(exp_dark, close_veil), 0.0, 0.985);
    return mix(srgb, vec3(0.0), dark_factor);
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

    // 2. Geometric flat normal + optional Normal Mapping
    vec3 geom_n = length(v_normal) > 1e-6 ? normalize(v_normal) : vec3(0.0, 1.0, 0.0);
    if (!gl_FrontFacing) {
        geom_n = -geom_n;
    }
    vec3 n = geom_n;
    if (u_normal_mapping_enabled != 0 && u_has_normal_tex != 0) {
        n = perturb_normal(geom_n, v_world_pos, v_uv);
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
        // SKETCH: emissive off; stylized pencil rendering is applied after lighting below.
        emissive = vec3(0.0);
    }

    // 4. Multi-light Blinn-Phong lighting
    vec3 diffuse_accum;
    vec3 spec_accum;
    evaluate_lighting(n, view_dir, u_roughness, closure_t, diffuse_accum, spec_accum);

    vec3 lit;
    if (u_object_state == 0) {
        lit = shade_pencil_sketch(albedo, diffuse_accum, geom_n, view_dir);
    } else {
        lit = albedo * diffuse_accum + spec_accum + emissive;
    }

    // 5. Soft highlight rolloff, map-edge fog (linear), sRGB encode, and perceptual darkness fog
    vec3 mapped = lit / (lit + vec3(1.0));
    vec3 scene_lin = clamp(mapped * 1.35, 0.0, 1.0);
    scene_lin = apply_edge_fog(scene_lin, emissive, closure_t);
    vec3 srgb = linear_to_srgb(clamp(scene_lin, 0.0, 1.0));
    srgb = apply_darkness_fog(srgb);
    out_color = vec4(srgb, alpha);
}
