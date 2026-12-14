// All optics use points. Glyphs live at a fixed density independent of the
// surface, so moving between displays doesn't restart a word.
struct Pill {
    layout_px: vec4f, // center in pixels, pixels per point, width
    light: vec4f,     // envelope, clock, processing, failure
    text: vec4f,      // line advance, pending advance, seconds at rest, reduce motion
    mask: vec4f,      // density, line end, radius, horizontal padding
}

override linear_target: bool = false;
@group(0) @binding(0) var<uniform> pill: Pill;
@group(0) @binding(1) var glyphs: texture_2d<f32>;
@group(0) @binding(2) var glyph_sampler: sampler;

@vertex
fn vertex(@builtin(vertex_index) index: u32) -> @builtin(position) vec4f {
    let vertices = array<vec2f, 3>(vec2f(-1.0, -1.0), vec2f(3.0, -1.0), vec2f(-1.0, 3.0));
    return vec4f(vertices[index], 0.0, 1.0);
}

fn ink(uv: vec2f) -> f32 {
    return textureSampleLevel(glyphs, glyph_sampler, uv, 0.0).a;
}

// The entering edge magnifies the letters. At the other edge the letters
// bend back into the glass as they slip out of view.
fn letters(p: vec2f, half_w: f32) -> vec3f {
    let left = half_w + p.x;
    let right = half_w - p.x;
    let edge = min(left, right);
    // The lens reaches farther in at the shoulders of each curved end.
    let bend = p.y * p.y;
    let lens = (1.0 - smoothstep(3.0, 19.0, edge - 0.02 * bend)) * (1.0 - pill.text.w);
    let side = sign(p.x);
    let inset = max(pill.mask.w, half_w - pill.text.x * 0.5);
    let shown = pill.text.x - pill.text.y;
    let offset = min(shown, 2.0 * (half_w - inset));
    let x = pill.mask.y - pill.text.x + left - inset + shown - offset;
    let curved = vec2f(x - side * lens * (1.55 + 0.027 * bend), p.y / (1.0 + 0.34 * lens));
    let texel = pill.mask.x / vec2f(textureDimensions(glyphs));
    let uv = curved * texel + vec2f(0.0, 0.5);
    let prism = vec2f(0.71, 0.12) * lens * texel;
    let coverage = vec3f(ink(uv - prism), ink(uv), ink(uv + prism));
    let fade = smoothstep(3.0, 13.0, left) * smoothstep(3.0, 12.0, right);
    let near = exp(-max(0.0, right - 21.0) * 0.011);
    let fresh = near * (0.51 + 0.49 * exp(-1.8 * pill.text.z));
    return coverage * fade * mix(vec3f(0.61, 0.62, 0.62), vec3f(0.99, 0.98, 0.96), fresh);
}

// A compact level meter fills the space until the first words arrive.
fn meter(p: vec2f, level: f32, time: f32, aa: f32) -> f32 {
    let bar = clamp(round(p.x / 4.0), -2.0, 2.0);
    let wave = 0.72 + 0.28 * cos(time * 13.0 - bar * 1.7);
    let h = (1.0 + 6.0 * level * wave) * (1.0 - 0.28 * abs(bar));
    let d = length(vec2f(p.x - bar * 4.0, max(abs(p.y) - h, 0.0)));
    return 1.0 - smoothstep(1.05 - aa, 1.05 + aa, d);
}

@fragment
fn fragment(@builtin(position) pos: vec4f) -> @location(0) vec4f {
    let p = (pos.xy - pill.layout_px.xy) / pill.layout_px.z;
    let half_w = pill.layout_px.w * 0.5;
    let radius = pill.mask.z;
    let cap = half_w - radius;
    let delta = p - vec2f(clamp(p.x, -cap, cap), 0.0);
    let depth = radius - length(delta);
    let aa = 0.68 / pill.layout_px.z;
    if (depth < -aa) { return vec4f(0.0); }
    let normal = delta / max(0.0001, length(delta));
    let time = pill.light.y;
    let processing = pill.light.z;
    let failed = pill.light.w > 0.5;
    let angle = time * 5.6 + 0.7;
    let orbit = pow(max(0.0, dot(normal, vec2f(cos(angle), sin(angle)))), 5.0);
    let stretch = smoothstep(0.0, 27.0, cap);
    // The open pill reaches full light at conversational levels.
    let pulse = 0.68 + 0.32 * sin(time * 8.0);
    let level = mix(min(1.0, pill.light.x * (1.0 + stretch)), pulse, processing);
    let speech = level * stretch;
    // The rim carries the highlight farther than the soft light inside.
    let distance = max(0.0, cap - p.x);
    let arc = orbit * (0.83 - 0.14 * level);
    let hot = mix(arc, exp(-distance / mix(22.0, 32.5, speech)), stretch);
    let glow = mix(arc, exp(-distance / 21.5), stretch);
    let intensity = mix(0.36, 1.0, level);
    let rim = 1.0 - smoothstep(0.9 - aa, 0.9 + aa, depth);
    let base = mix(vec3f(0.255, 0.125, 0.14), vec3f(0.16, 0.09, 0.10), stretch);
    let line = mix(base, mix(vec3f(0.45, 0.12, 0.15),
        vec3f(0.875, 0.16, 0.225), level), hot);
    let falloff = exp(-max(0.0, depth - 0.85) / mix(2.7, 2.88, speech));
    let light = mix(0.28, 1.0, stretch) * intensity * glow * falloff;
    let tint = mix(vec3f(0.061, 0.034, 0.038), vec3f(0.030, 0.039, 0.038), stretch);
    let glass = tint + vec3f(0.48, 0.019, 0.072) * (light * mix(1.08, 1.315, speech));
    // A narrow reflection on the upper bevel follows the cap, not the letters.
    let facing = dot(vec2f(abs(normal.x), -normal.y), vec2f(0.68, 0.733));
    let bevel = 1.0 - smoothstep(0.0, 0.95, abs(depth - 1.35));
    let glint = smoothstep(0.84, 1.0, facing) * bevel;
    var color = mix(mix(glass, line, rim), vec3f(1.0, 0.8, 0.76), 0.105 * glint);
    if (failed) {
        let stem = length(vec2f(p.x, p.y - clamp(p.y, -5.0, 1.0)));
        let dot = length(p - vec2f(0.0, 5.0));
        color = mix(color, vec3f(1.0, 0.35, 0.4), 1.0 - smoothstep(1.2 - aa, 1.2 + aa, min(stem, dot)));
    } else if (pill.text.x > 0.0) {
        let glyph = letters(p, half_w);
        color += glyph * (1.0 - color);
    } else {
        color = mix(color, vec3f(1.0, 0.42, 0.46), meter(p, level, time, aa));
    }
    let alpha = smoothstep(-aa, aa, depth) * mix(0.97, 1.0, rim);
    if (linear_target) {
        color = select(pow((color + 0.055) / 1.055, vec3f(2.4)), color / 12.92, color <= vec3f(0.04045));
    }
    return vec4f(color * alpha, alpha);
}
