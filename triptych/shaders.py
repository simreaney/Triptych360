"""GLSL 3.30 shaders (3.30 keeps macOS working, which stops at OpenGL 4.1)."""

PANO_VERTEX = """
#version 330 core
out vec2 v_pos;
void main() {
    v_pos = vec2(gl_VertexID & 1, gl_VertexID >> 1) * 2.0 - 1.0;
    gl_Position = vec4(v_pos, 0.0, 1.0);
}
"""

# layout_mode: 0 = RGB, 1 = Y + interleaved UV, 2 = Y + U + V.
PANO_FRAGMENT = """
#version 330 core
uniform sampler2D tex0;
uniform sampler2D tex1;
uniform sampler2D tex2;
uniform int layout_mode;
uniform bool swap_uv;
uniform bool full_range;
uniform bool bt601;
uniform float sample_scale;
uniform mat3 rot;
uniform float tan_half;
uniform float aspect;

in vec2 v_pos;
out vec4 f_color;
const float PI = 3.14159265359;

vec3 yuv_to_rgb(vec3 yuv) {
    if (full_range) {
        yuv -= vec3(0.0, 0.50196, 0.50196);
    } else {
        yuv = (yuv - vec3(0.06275, 0.50196, 0.50196)) * vec3(1.16438, 1.13839, 1.13839);
    }
    vec4 k = bt601 ? vec4(1.402, 0.344136, 0.714136, 1.772)
                   : vec4(1.5748, 0.187324, 0.468124, 1.8556);
    return vec3(yuv.x + k.x * yuv.z, yuv.x - k.y * yuv.y - k.z * yuv.z, yuv.x + k.w * yuv.y);
}

void main() {
    vec3 ray = rot * normalize(vec3(v_pos.x * tan_half, v_pos.y * tan_half / aspect, -1.0));
    // Row 0 of the texture is the TOP of the picture.
    vec2 uv = vec2(atan(ray.x, -ray.z) / (2.0 * PI) + 0.5, 0.5 - asin(clamp(ray.y, -1.0, 1.0)) / PI);
    // Undo the jump where the picture wraps, or a thin line shows directly behind.
    vec2 dx = dFdx(uv), dy = dFdy(uv);
    dx.x -= round(dx.x);
    dy.x -= round(dy.x);
    vec3 c = textureGrad(tex0, uv, dx, dy).rgb;
    if (layout_mode != 0) {
        vec2 chroma = layout_mode == 1 ? textureGrad(tex1, uv, dx, dy).rg
                                       : vec2(textureGrad(tex1, uv, dx, dy).r, textureGrad(tex2, uv, dx, dy).r);
        if (swap_uv) chroma = chroma.yx;
        c = yuv_to_rgb(vec3(c.r, chroma) * sample_scale);
    }
    f_color = vec4(clamp(c, 0.0, 1.0), 1.0);
}
"""

# Point data lives in textures, because textures can be shared between windows.
POINT_VERTEX = """
#version 330 core
uniform sampler2D positions;
uniform sampler2D colours;
uniform mat4 view;
uniform mat4 proj;
uniform float radius;
uniform float viewport_width;
out vec3 v_color;
flat out float v_size;
void main() {
    int width = textureSize(positions, 0).x;
    ivec2 at = ivec2(gl_VertexID % width, gl_VertexID / width);
    vec4 cam = view * vec4(texelFetch(positions, at, 0).xyz, 1.0);
    gl_Position = proj * cam;
    v_size = clamp(radius * proj[0][0] * viewport_width / max(-cam.z, 0.0001), 1.0, 64.0);
    gl_PointSize = v_size;
    v_color = texelFetch(colours, at, 0).rgb;
}
"""

POINT_FRAGMENT = """
#version 330 core
in vec3 v_color;
flat in float v_size;
out vec4 f_color;
void main() {
    if (v_size > 3.0) {
        vec2 uv = gl_PointCoord * 2.0 - 1.0;
        if (dot(uv, uv) > 1.0) discard;
    }
    f_color = vec4(v_color, 1.0);
}
"""

# Three RGBA32F texels per splat:
#   0: x y z cxx | 1: cxy cxz cyy cyz | 2: czz r*256+a g b   (colours 0-255)
SPLAT_VERTEX = """
#version 330 core
in uint in_index;
uniform sampler2D splats;
uniform mat4 view;
uniform mat4 proj;
uniform vec2 viewport;
out vec4 v_color;
out vec2 v_offset;
void main() {
    vec2 corner = (vec2(gl_VertexID & 1, gl_VertexID >> 1) * 2.0 - 1.0) * 2.0;
    int per_row = textureSize(splats, 0).x / 3;
    int i = int(in_index);
    ivec2 at = ivec2((i % per_row) * 3, i / per_row);
    vec4 a = texelFetch(splats, at, 0);
    vec4 b = texelFetch(splats, at + ivec2(1, 0), 0);
    vec4 c = texelFetch(splats, at + ivec2(2, 0), 0);

    gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
    v_color = vec4(0.0);
    v_offset = corner;
    vec4 cam = view * vec4(a.xyz, 1.0);
    vec4 clip = proj * cam;
    float z = -cam.z;
    if (z < 0.01 || any(greaterThan(abs(clip.xy), vec2(1.3 * clip.w)))) return;

    mat3 cov = mat3(a.w, b.x, b.y,  b.x, b.z, b.w,  b.y, b.w, c.x);
    mat3 v = mat3(view);
    mat3 s = v * cov * transpose(v);
    // How the splat's 3D shape flattens on to the screen, in pixels.
    vec2 focal = vec2(proj[0][0], proj[1][1]) * viewport * 0.5;
    vec3 jx = vec3(focal.x / z, 0.0, focal.x * cam.x / (z * z));
    vec3 jy = vec3(0.0, focal.y / z, focal.y * cam.y / (z * z));
    float xx = dot(jx, s * jx) + 0.3, yy = dot(jy, s * jy) + 0.3, xy = dot(jx, s * jy);
    float mid = 0.5 * (xx + yy);
    float spread = length(vec2(0.5 * (xx - yy), xy));
    float l1 = mid + spread, l2 = max(mid - spread, 0.1);
    vec2 axis = abs(xy) < 1e-6 ? (xx >= yy ? vec2(1.0, 0.0) : vec2(0.0, 1.0)) : normalize(vec2(xy, l1 - xx));
    vec2 major = min(sqrt(2.0 * l1), 1024.0) * axis;
    vec2 minor = min(sqrt(2.0 * l2), 1024.0) * vec2(axis.y, -axis.x);

    float red = floor(c.y / 256.0);
    v_color = vec4(red, c.z, c.w, c.y - red * 256.0) / 255.0;
    gl_Position = vec4(clip.xy / clip.w + (corner.x * major + corner.y * minor) * 2.0 / viewport, 0.0, 1.0);
}
"""

SPLAT_FRAGMENT = """
#version 330 core
in vec4 v_color;
in vec2 v_offset;
out vec4 f_color;
void main() {
    float r2 = dot(v_offset, v_offset);
    if (r2 > 4.0) discard;
    float alpha = v_color.a * exp(-r2);
    f_color = vec4(v_color.rgb * alpha, alpha);
}
"""
