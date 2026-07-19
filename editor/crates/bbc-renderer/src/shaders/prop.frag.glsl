#version 450

// AI-detail prop shading: single 2D texture (the result's own baked texture,
// or a 1x1 white fallback) modulated by the material base-color carried in
// the vertex color, lit with the same sun/ambient rig as the world.
// Double-sided lambert (abs) because generated meshes may have either winding.

layout(location = 0) in vec3 frag_normal_ws;
layout(location = 1) in vec4 frag_color;
layout(location = 2) in vec3 frag_pos_ws;
layout(location = 3) in vec2 frag_uv;

layout(set = 0, binding = 0) uniform Camera {
    mat4  view_proj;
    vec4  camera_pos;
    vec4  sun_dir;
    vec4  sun_color;
    vec4  ambient;
} cam;

layout(set = 0, binding = 1) uniform sampler2D prop_tex;

layout(location = 0) out vec4 out_color;

void main() {
    vec3 n = normalize(frag_normal_ws);
    vec3 l = normalize(cam.sun_dir.xyz);

    vec3 base_color = texture(prop_tex, frag_uv).rgb * frag_color.rgb;

    float ndotl   = abs(dot(n, l));
    vec3  diffuse = base_color * cam.sun_color.rgb * ndotl * cam.sun_dir.w;
    vec3  ambient = base_color * cam.ambient.rgb * cam.ambient.w;

    out_color = vec4(diffuse + ambient, 1.0);
}
