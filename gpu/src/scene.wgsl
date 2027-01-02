// One shader for native WebGPU, Vulkan, Metal and GLES3. RGBA8 attachments
// store BGR in xyz so the mapped bytes are already little-endian ARGB8888.
struct Globals {
    vp: mat4x4f, shadow: mat4x4f, eye_time: vec4f, sky: vec4f, ground: vec4f,
    top: vec4f, bottom: vec4f, directions: array<vec4f,16>, colors: array<vec4f,16>,
    viewport: vec4f,
}
@group(0) @binding(0) var<uniform> g: Globals;
@group(1) @binding(0) var shadow_map: texture_depth_2d;
@group(1) @binding(1) var shadow_sampler: sampler_comparison;
@group(1) @binding(2) var image: texture_2d<f32>;
@group(2) @binding(0) var albedo_map: texture_2d<f32>;

struct Vertex {
    @location(0) pos: vec3f, @location(1) normal: vec3f, @location(2) uv: vec2f, @location(3) rgb: vec3f,
    @location(4) x: vec4f, @location(5) y: vec4f, @location(6) z: vec4f, @location(7) t: vec4f,
    @location(8) color: vec4f, @location(9) emission: vec4f, @location(10) params: vec4f,
}
struct Pixel {
    @builtin(position) pos: vec4f,
    @location(0) world: vec3f, @location(1) normal: vec3f, @location(2) local: vec3f,
    @location(3) color: vec4f, @location(4) @interpolate(flat) emission: vec4f,
    @location(5) @interpolate(flat) params: vec4f,
    @location(6) uv: vec2f,
}

const PI: f32 = 3.14159265359;
const TAU: f32 = 6.28318530718;

// ---------------------------------------------------------------------------
// Physical GPU Gerstner wave spectrum (mode 15: SSC_SHADE_OCEAN).
// Matches the Rust buoyancy solver in rust-sokol-ocean so floating buoys and
// lighthouse shadows stay phase-locked with GPU-displaced ocean crests.
// ---------------------------------------------------------------------------
struct OceanSample {
    disp: vec3f,
    normal: vec3f,
    crest_foam: f32,
}

fn eval_gerstner_ocean(xz: vec2f, t: f32, amp_scale: f32, chop_scale: f32) -> OceanSample {
    // 8 directional trochoidal components (dir.xy, wavelength, amplitude)
    let dirs = array<vec2f, 8>(
        vec2f( 0.860,  0.510),
        vec2f( 0.940, -0.341),
        vec2f( 0.480,  0.877),
        vec2f(-0.348,  0.937),
        vec2f( 0.760, -0.650),
        vec2f( 0.220, -0.975),
        vec2f(-0.780, -0.626),
        vec2f( 0.984,  0.178),
    );
    let wavelengths = array<f32, 8>(19.0, 12.2, 7.6, 5.1, 3.3, 2.25, 1.52, 0.98);
    let amps        = array<f32, 8>(0.34, 0.21, 0.125, 0.082, 0.048, 0.030, 0.018, 0.010);
    let steeps      = array<f32, 8>(0.42, 0.38, 0.34, 0.30, 0.26, 0.24, 0.20, 0.18);

    var disp = vec3f(0.0);
    var tang = vec3f(1.0, 0.0, 0.0); // dP/dx
    var bita = vec3f(0.0, 0.0, 1.0); // dP/dz
    var compress = 0.0;

    let a_s = max(amp_scale, 0.0);
    let q_s = clamp(chop_scale, 0.1, 1.35);

    for (var i = 0u; i < 8u; i++) {
        let d = dirs[i];
        let k = TAU / wavelengths[i];
        let w = sqrt(9.81 * k); // Deep-water gravity dispersion
        let a = amps[i] * a_s;
        // Clamp steepness * k * a so wave crests stay sharp without self-folding
        let qk = min(steeps[i] * q_s * k * a, 0.145);
        let q = qk / max(k * a, 1e-5);
        let phase = k * dot(d, xz) - w * t;
        let s = sin(phase);
        let c = cos(phase);

        disp.x += q * a * d.x * c;
        disp.y += a * s;
        disp.z += q * a * d.y * c;

        let wa = k * a;
        let qwa_s = q * wa * s;
        let wa_c = wa * c;

        tang.x -= d.x * d.x * qwa_s;
        tang.y += d.x * wa_c;
        tang.z -= d.x * d.y * qwa_s;

        bita.x -= d.x * d.y * qwa_s;
        bita.y += d.y * wa_c;
        bita.z -= d.y * d.y * qwa_s;

        compress += qwa_s;
    }

    let nrm = normalize(cross(bita, tang));
    // Jacobian determinant measures horizontal surface compression at sharp crests
    let jac = tang.x * bita.z - tang.z * bita.x;
    let crest = saturate((0.935 - jac) * 3.1 + max(disp.y, 0.0) * 0.30 + compress * 0.18);
    return OceanSample(disp, nrm, crest);
}

@vertex fn vs_full(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
    return vec4f(f32(i & 1u)*4.0-1.0, f32(i & 2u)*2.0-1.0, 0, 1);
}
@fragment fn bg(@builtin(position) coord: vec4f) -> @location(0) vec4f {
    let p = floor(coord.xy * select(1.0,0.5,g.viewport.z == 2.0));
    var rgb = mix(g.top.rgb, g.bottom.rgb, p.y / max(g.viewport.y-1.0,1.0));
    if g.viewport.w > 0 && (u32(p.y)&31u)==0u && (u32(p.x)&1u)==0u {
        rgb += vec3f(10,12,16)/255.0;
    }
    return vec4f(rgb.bgr,1);
}
@vertex fn vs_shadow(v: Vertex) -> @builtin(position) vec4f {
    return g.shadow * (mat4x4f(v.x,v.y,v.z,v.t) * vec4f(v.pos,1));
}
@vertex fn vs_mesh(v: Vertex) -> Pixel {
    var o: Pixel;
    let mode = u32(v.emission.w + 0.5);
    let model = mat4x4f(v.x,v.y,v.z,v.t);

    if mode == 15u {
        // Ocean surface: v.pos.xz = rest plane, v.rgb = (depth, shore_prox, damping)
        // v.emission.xyz = (sea_amp, chop_scale, foam_strength)
        let rest_w = (model * vec4f(v.pos, 1.0)).xyz;
        let depth = v.rgb.x;
        let shore = v.rgb.y;
        let damp = clamp(v.rgb.z, 0.15, 1.0);
        // Smooth distance attenuation on macro displacement near the far horizon
        let dist_cam = length(rest_w.xz - g.eye_time.xz);
        let far_fade = 1.0 - smoothstep(32.0, 107.0, dist_cam);
        let wave = eval_gerstner_ocean(rest_w.xz, g.eye_time.w, v.emission.x * damp * far_fade, v.emission.y);
        let w = vec4f(rest_w + wave.disp, 1.0);
        let clip = g.vp * w;
        o.pos = vec4f(clip.xy, 0.5 * (clip.z + clip.w), clip.w);
        o.world = w.xyz;
        o.normal = wave.normal;
        o.color = v.color;
        o.local = vec3f(depth + wave.disp.y, shore, wave.crest_foam);
        o.emission = v.emission;
        o.params = v.params;
        o.uv = rest_w.xz;
        return o;
    }

    let w = model * vec4f(v.pos,1);
    let clip = g.vp * w;
    o.pos = vec4f(clip.xy,0.5*(clip.z+clip.w),clip.w);
    o.world = w.xyz;
    let co = mat3x3f(cross(v.y.xyz,v.z.xyz),cross(v.z.xyz,v.x.xyz),cross(v.x.xyz,v.y.xyz));
    o.normal = normalize(co * v.normal) * select(1.0,-1.0,dot(v.x.xyz,co[0])<0);
    o.color = v.color;
    if (u32(v.params.w)&1u)!=0u { o.color = vec4f(v.color.rgb*v.rgb,v.color.a); }
    o.local = select(v.pos,v.rgb,v.emission.w==10);
    o.emission = v.emission;
    o.params = v.params;
    o.uv = v.uv;
    return o;
}

fn lighting(p: Pixel, n: vec3f, mode: u32, linear: bool) -> vec3f {
    let base = p.color.rgb;
    if mode==2u { return n*0.5+0.5; }
    if mode==4u || mode==1u || mode>=6u { return base + p.emission.rgb; }
    let v = normalize(g.eye_time.xyz-p.world);
    let edge = saturate(1.0-abs(dot(n,v)));
    if mode==3u {
        let pulse = 0.72+0.28*sin(p.world.y*16.0-g.eye_time.w*5.0);
        return (vec3f(0.12,0.68,0.95)+vec3f(0.7,0.35,0.2)*pow(edge,2.1))*pulse+base*vec3f(0.25,0.25,0.2);
    }
    let metal = p.params.x;
    let rough = clamp(p.params.y,0.06,1.0);
    let shine = 4.0+96.0*(1.0-rough)*(1.0-rough);
    let spec = (0.18+0.72*metal)*(1.15-0.65*rough)*mix(vec3f(1),base,metal);
    var c = base*mix(g.ground.rgb,g.sky.rgb,n.y*0.5+0.5)+p.emission.rgb;
    for (var i=0u; i<u32(g.ground.w); i++) {
        let l = g.directions[i].xyz;
        let d = dot(n,l);
        if d>0.0 {
            c += g.colors[i].rgb*base*(d*(1.0-0.45*metal));
            if mode!=5u { c += g.colors[i].rgb*spec*pow(saturate(dot(n,normalize(l+v))),shine); }
        }
    }
    if p.params.z>0.001 { c += g.sky.rgb*(1.4*p.params.z*pow(edge,2.8)); }
    return select(c/(1.0+0.18*c),c,linear);
}

fn hash(p: vec2i) -> f32 {
    var v = u32(p.x)*374761393u + u32(p.y)*668265263u;
    v = (v^(v>>13u))*1274126177u;
    return f32(v>>8u)/16777216.0;
}
fn noise(p: vec2f) -> f32 {
    let i = vec2i(floor(p));
    let f = smoothstep(vec2f(0),vec2f(1),fract(p));
    return mix(mix(hash(i),hash(i+vec2i(1,0)),f.x),mix(hash(i+vec2i(0,1)),hash(i+vec2i(1)),f.x),f.y);
}

// Smooth value noise with exact analytic derivatives (value, d/dx, d/dy)
fn noise_deriv(p: vec2f) -> vec3f {
    let i = vec2i(floor(p));
    let f = fract(p);
    // Quintic C2 interpolation curve & derivative
    let u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
    let du = 30.0 * f * f * (f * (f - 2.0) + 1.0);
    let a = hash(i);
    let b = hash(i + vec2i(1, 0));
    let c = hash(i + vec2i(0, 1));
    let d = hash(i + vec2i(1, 1));
    let k0 = a;
    let k1 = b - a;
    let k2 = c - a;
    let k3 = a - b - c + d;
    let val = k0 + k1 * u.x + k2 * u.y + k3 * u.x * u.y;
    let grad = du * vec2f(k1 + k3 * u.y, k2 + k3 * u.x);
    return vec3f(val, grad.x, grad.y);
}

fn fbm4(p_in: vec2f) -> f32 {
    var p = p_in;
    var sum = 0.0;
    var amp = 0.5;
    let rot = mat2x2f(0.80, -0.60, 0.60, 0.80);
    for (var i = 0u; i < 4u; i++) {
        sum += amp * noise(p);
        p = rot * p * 2.03 + vec2f(17.1, 31.7);
        amp *= 0.5;
    }
    return sum;
}

// ACES Filmic Tone Mapping (Narkowicz fit)
fn aces_tonemap(x: vec3f) -> vec3f {
    let a = 2.51;
    let b = 0.03;
    let c = 2.43;
    let d = 0.59;
    let e = 0.14;
    return saturate((x * (a * x + b)) / (x * (c * x + d) + e));
}

// Physically inspired atmospheric sky (shared between Sky Dome & Ocean Fresnel reflection)
fn eval_sky(dir_in: vec3f, sun_dir: vec3f, sun_col: vec3f, t: f32) -> vec3f {
    let dir = normalize(dir_in);
    let y = max(dir.y, 0.0);
    let sun_dot = max(dot(dir, sun_dir), 0.0);
    let sun_elev = saturate(sun_dir.y);

    // g.top / g.bottom are unpacked sRGB 0..1; linearize before physical scattering & ACES
    let top_lin = pow(max(g.top.rgb, vec3f(0.0)), vec3f(2.2));
    let bot_lin = pow(max(g.bottom.rgb, vec3f(0.0)), vec3f(2.2));
    let zenith = top_lin * 0.88;
    let mid_sky = mix(bot_lin, top_lin, 0.48);
    let horizon = bot_lin * 1.12;
    let g1 = 1.0 - exp(-y * 12.0);
    let g2 = 1.0 - exp(-y * 5.0);
    var sky = mix(horizon, mid_sky, g1);
    sky = mix(sky, zenith, g2);

    // Focused Mie forward-scattering golden/silver glow near the sun & low horizon
    let horizon_band = exp(-y * 6.5);
    let sun_luma = max(max(sun_col.r, max(sun_col.g, sun_col.b)), 0.001);
    let sun_tint = sun_col / sun_luma;
    let sky_bright = saturate((bot_lin.r + bot_lin.g + bot_lin.b) * 1.15 + 0.12);
    let mie_horizon = pow(sun_dot, 5.0) * horizon_band * (0.28 * sky_bright);
    let mie_aura = pow(sun_dot, 22.0) * (0.028 + 0.22 * sky_bright);
    let mie_corona = pow(sun_dot, 390.0) * (0.13 + 1.35 * sky_bright);
    sky += sun_tint * (mie_horizon + mie_aura + mie_corona);

    // Crisp solar / lunar disk
    let disk = smoothstep(0.99990, 0.99994, sun_dot);
    sky += sun_tint * (disk * 14.0 + 2.2 * pow(sun_dot, 3100.0));

    // Subtle twinkling stars in dark night sky
    let night_k = saturate((0.08 - bot_lin.r) * 14.0) * smoothstep(0.05, 0.30, dir.y);
    if night_k > 0.02 {
        let star_uv = dir.xz / (dir.y + 0.35) * 81.0;
        let h_st = hash(vec2i(floor(star_uv)));
        let star = smoothstep(0.992, 1.0, h_st) * (1.0 - smoothstep(0.0, 0.23, length(fract(star_uv) - 0.5)));
        sky += vec3f(0.85, 0.92, 1.0) * star * night_k * 0.75;
    }

    // Dramatic sunlit cumulus/cirrus clouds projected on atmospheric shell
    if dir.y > 0.015 {
        // Perspective compression at the horizon and wind shear across two cloud layers.
        let uv_c = dir.xz * vec2f(1.25, 2.1) / (dir.y + 0.085) - t * vec2f(0.014, 0.005);
        let n1 = fbm4(uv_c);
        let n2 = fbm4(uv_c * 4.8 + n1 * 1.7 - vec2f(t * 0.012, 0.0));
        let density = n1 * 0.70 + n2 * 0.30;
        let cloud = smoothstep(0.465, 0.635, density) * smoothstep(0.015, 0.12, dir.y);
        let rim = pow(sun_dot, 7.0);
        let bright = sun_tint * (0.24 + 0.7 * sun_elev + 0.72 * rim) * sky_bright;
        let dark = mix(zenith, horizon, 0.20) * 0.42;
        let lit = saturate(0.72 + 0.5 * sun_elev - 3.8 * (density - 0.49) + 0.3 * (n2 - n1));
        let cloud_col = mix(dark, bright, lit) + sun_tint * 0.26 * rim * (1.0 - cloud);
        sky = mix(sky, cloud_col, cloud * 0.87);
    }

    // Gentle marine horizon haze
    let mist = exp(-abs(dir.y) * 18.0) * 0.28;
    sky = mix(sky, horizon * 0.92 + sun_tint * pow(sun_dot, 5.0) * 0.16 * sky_bright, mist);
    return max(sky, vec3f(0.0));
}

// Each ripple band has a different propagation speed. Transform its slope
// back to world space and band-limit it by the projected pixel footprint.
fn ocean_micro_normal(xz: vec2f, t: f32, footprint: f32, chop: f32) -> vec2f {
    var grad = vec2f(0.0);
    let freqs = array<f32, 6>(1.4, 3.1, 6.8, 14.5, 30.0, 64.0);
    let amps = array<f32, 6>(0.071, 0.073, 0.074, 0.067, 0.049, 0.035);
    let wind = array<vec2f, 6>(vec2f(0.80,0.60), vec2f(0.38,0.925),
        vec2f(0.98,-0.20), vec2f(0.61,0.79), vec2f(-0.18,0.98), vec2f(0.90,0.435));
    for (var i = 0u; i < 6u; i++) {
        let f = freqs[i];
        let att = 1.0 - smoothstep(0.18, 0.95, f * footprint);
        if att <= 0.0 { break; }
        let d = wind[i];
        let across = vec2f(-d.y, d.x) * 0.43;
        let q = vec2f(dot(xz, d), dot(xz, across)) * f - vec2f(sqrt(f * 2.25), 0.13) * t;
        let nd = noise_deriv(q);
        grad += (d * nd.y + across * nd.z) * (amps[i] * chop * att);
    }
    return grad;
}

// Animated dual-layer refracted underwater caustics
fn eval_caustics(xz: vec2f, t: f32) -> f32 {
    let p1 = xz * 1.45 + vec2f(t * 0.32, -t * 0.24);
    let p2 = xz * 2.10 + vec2f(-t * 0.27, t * 0.36);
    let w1 = abs(noise(p1) * 2.0 - 1.0);
    let w2 = abs(noise(p2) * 2.0 - 1.0);
    let net = pow(saturate(1.0 - min(w1, w2)), 3.2);
    return net;
}

// 9-tap (3x3) PCF soft shadow factor in [0 = full shadow, 1 = fully lit]
fn sample_shadow_pcf(world_pos: vec3f, bias: f32) -> f32 {
    if g.sky.w <= 0.0 {
        return 1.0;
    }
    let q = g.shadow * vec4f(world_pos, 1.0);
    if any(abs(q.xy) >= vec2f(1.0)) || q.z <= 0.0 {
        return 1.0;
    }
    let uv = q.xy * vec2f(0.5, -0.5) + 0.5;
    let ref_z = clamp(q.z - bias, 0.0, 1.0);
    let texel = 1.0 / 1024.0;
    var vis = 0.0;
    for (var dy = -1; dy <= 1; dy++) {
        for (var dx = -1; dx <= 1; dx++) {
            vis += textureSampleCompareLevel(
                shadow_map,
                shadow_sampler,
                uv + vec2f(f32(dx), f32(dy)) * texel * 1.25,
                ref_z,
            );
        }
    }
    return vis / 9.0;
}

// Physically based Cook-Torrance GGX specular lobe
fn ggx_specular(n: vec3f, v: vec3f, l: vec3f, rough: f32, f0: f32) -> f32 {
    let ndl = max(dot(n, l), 0.0);
    let ndv = max(dot(n, v), 0.001);
    if ndl <= 0.0 {
        return 0.0;
    }
    let h = normalize(l + v);
    let ndh = max(dot(n, h), 0.0);
    let vdh = max(dot(v, h), 0.0);

    let a = max(rough * rough, 0.0012);
    let a2 = a * a;
    let denom = ndh * ndh * (a2 - 1.0) + 1.0;
    let d_ggx = a2 / max(PI * denom * denom, 1e-10);

    let k = (rough + 1.0) * (rough + 1.0) * 0.125;
    let g_v = ndv / (ndv * (1.0 - k) + k);
    let g_l = ndl / (ndl * (1.0 - k) + k);
    let g_smith = g_v * g_l;

    let fres = f0 + (1.0 - f0) * pow(1.0 - vdh, 5.0);
    return (d_ggx * g_smith * fres) / max(4.0 * ndv * ndl, 0.001) * ndl;
}

fn shade_ocean(p: Pixel) -> vec3f {
    let t = g.eye_time.w;
    let to_eye = g.eye_time.xyz - p.world;
    let dist = length(to_eye);
    let v = to_eye / max(dist, 1e-4);

    let sun_dir = select(normalize(vec3f(0.5, 0.35, -0.78)), normalize(g.directions[0].xyz), g.ground.w > 0.5);
    let sun_col = select(vec3f(1.2, 0.9, 0.6), g.colors[0].rgb, g.ground.w > 0.5);

    let depth = max(p.local.x, 0.05);
    let shore = saturate(p.local.y);
    let crest_foam = saturate(p.local.z);
    let chop_scale = max(p.emission.y, 0.25);
    let foam_gain = max(p.emission.z, 0.0);

    let footprint = max(length(dpdx(p.uv)), length(dpdy(p.uv)));
    let gust = 0.70 + 0.56 * noise(p.uv * 0.44 - t * vec2f(0.31, 0.12));
    // Once the mesh flattens, retain the angular spread of unresolved
    // swells. Stretch the wavelength with range to avoid a mirror strip
    // or sub-pixel flicker at the horizon.
    let offshore = smoothstep(42.0, 115.0, dist);
    let q = p.uv / (1.0 + 0.006 * dist);
    let swell = vec2f(noise(q * 0.49 - t * 0.32), noise(q * 0.76 + t * 0.24)) - 0.5;
    let micro = ocean_micro_normal(p.uv, t, footprint, chop_scale * gust)
              + swell * (offshore * 0.31 * chop_scale);
    let macro_n = normalize(p.normal);
    var n = normalize(vec3f(macro_n.x - micro.x, macro_n.y, macro_n.z - micro.y));
    // Ensure grazing normal never dips below horizon relative to view vector
    if dot(n, v) < 0.02 {
        n = normalize(n + v * (0.02 - dot(n, v)));
    }
    let ndv = saturate(dot(n, v));

    // 2. Real hardware PCF soft shadow from island/lighthouse/buoy + wave self-shadow
    let shadow_map_vis = sample_shadow_pcf(p.world, 0.00055);
    let macro_ndl = dot(macro_n, sun_dir);
    let self_shadow = smoothstep(-0.22, 0.30, macro_ndl);
    let shadow_vis = shadow_map_vis * mix(0.42, 1.0, self_shadow);

    // 3. Schlick Fresnel for pure seawater (IOR = 1.333 -> F0 = 0.02)
    let fresnel = clamp(0.02 + 0.98 * pow(1.0 - ndv, 5.0), 0.02, 0.96);

    // 4. Physical reflected sky along R = reflect(-V, N)
    var r_dir = reflect(-v, n);
    // Downward reflections meet another wave face rather than a bright sky.
    let sky_visibility = smoothstep(-0.09, 0.075, r_dir.y);
    r_dir.y = max(r_dir.y, 0.012);
    let sky_refl = eval_sky(r_dir, sun_dir, sun_col, t) * mix(0.52, 0.92, shadow_map_vis)
                 * mix(0.27, 1.0, sky_visibility) * (1.0 - 0.49 * offshore);

    // 5. Beer-Lambert depth absorption + shallow reef seabed + animated caustics
    let deep_col = p.color.rgb;
    let shallow_scatter = vec3f(0.022, 0.158, 0.144);
    // Snell's law bounds underwater path length even at grazing angles.
    let cos_water = sqrt(1.0 - (1.0 - ndv * ndv) / (1.333 * 1.333));
    let optical_depth = depth * (1.0 / cos_water + 1.0);
    let absorption = exp(-vec3f(0.48, 0.15, 0.07) * optical_depth);

    // Diffuse & volumetric scattering inside the water column
    let sky_amb = mix(g.ground.rgb, g.sky.rgb, 0.65);
    let water_ndl = saturate(dot(n, sun_dir) * 0.65 + 0.35);
    var water_body = mix(deep_col, shallow_scatter, exp(-depth * 0.34));
    water_body *= (sky_amb * 0.68 + sun_col * water_ndl * 0.34 * shadow_vis);

    // Refracted sandy/coral seabed + animated caustics in shallow water
    if depth < 5.5 {
        let refr_xz = p.uv + n.xz * min(depth * 0.32, 1.1);
        let sand_var = 0.85 + 0.25 * noise(refr_xz * 1.8);
        let seabed_albedo = mix(vec3f(0.28, 0.30, 0.25), vec3f(0.62, 0.54, 0.39), saturate(shore * 1.3 + 0.18)) * sand_var;
        let caustic = eval_caustics(refr_xz, t) * exp(-depth * 0.42);
        let seabed_lit = seabed_albedo * (sky_amb * 0.45 + sun_col * (0.45 + caustic * 1.75) * shadow_vis);
        water_body = mix(water_body, seabed_lit, absorption * (1.0 - smoothstep(0.15, 5.5, depth)));
    }

    // 6. Wave-crest Subsurface Scattering (emerald/turquoise backlit translucency)
    let back_scatter = pow(saturate(dot(v, normalize(-sun_dir + n * 0.45))), 3.2);
    let crest_thinness = smoothstep(0.05, 0.84, p.world.y + crest_foam * 0.38);
    let sss_intensity = max(p.params.z, 0.5);
    let day_scale = saturate((g.bottom.r + g.bottom.g + g.bottom.b) * 0.55 + 0.12);
    let sss = vec3f(0.016, 0.105, 0.092) * sun_col * (back_scatter * 0.70 + 0.14 * saturate(dot(n, sun_dir)))
            * crest_thinness * (1.0 - fresnel) * shadow_vis * sss_intensity * day_scale;

    // 7. Dual-lobe Cook-Torrance GGX sun glitter (razor-sharp sparkling facet + golden sheen)
    let dist_rough = smoothstep(0.02, 0.52, footprint);
    let r_tight = mix(max(p.params.y, 0.115), 0.235, dist_rough);
    let r_broad = mix(0.205, 0.32, dist_rough);
    let spec_sun = (ggx_specular(n, v, sun_dir, r_tight, 0.020) * 0.48
                  + ggx_specular(n, v, sun_dir, r_broad, 0.020) * 0.22) * sun_col * shadow_vis;

    // Additional dynamic lights (e.g., lighthouse warm rotating beam in light slot 1)
    var spec_extra = vec3f(0.0);
    let light_cnt = u32(g.ground.w);
    for (var li = 1u; li < min(light_cnt, 4u); li++) {
        let ld = normalize(g.directions[li].xyz);
        let lc = g.colors[li].rgb;
        spec_extra += ggx_specular(n, v, ld, mix(0.15, 0.24, dist_rough), 0.020) * lc * 0.12;
    }

    // 8. Combine refracted body + SSS + Fresnel sky reflection + GGX sun glitter
    var col = mix(water_body + sss, sky_refl, fresnel) + spec_sun + spec_extra;

    // 9. Multi-octave whitecap & surging shoreline surf foam
    let flow = p.uv - t * vec2f(0.29, 0.12);
    let eddy = fbm4(flow * 1.65);
    let lace_uv = flow + vec2f(eddy, eddy * 0.6) * 0.43;
    let bubbles = noise(lace_uv * 17.0);
    let lace = 1.0 - smoothstep(0.0, 0.135, abs(noise(lace_uv * 7.8) + 0.29 * bubbles - 0.65));
    let froth = saturate(0.20 + 0.44 * lace + 0.72 * (bubbles - 0.28));
    let crest_mask = smoothstep(0.28, 0.72, crest_foam * sqrt(foam_gain) + (eddy - 0.48) * 0.87 + 0.28 * (bubbles - 0.5));
    let surf = shore + (eddy - 0.47) * 0.58 + 0.11 * sin(depth * 7.5 + t * 2.7 + eddy * 6.0);
    let shore_mask = smoothstep(0.16, 0.74, surf) + 0.42 * (1.0 - smoothstep(0.05, 0.50, depth));
    let foam = saturate((crest_mask + shore_mask) * froth * min(foam_gain, 1.15));

    if foam > 0.005 {
        let foam_lit = vec3f(0.95, 0.97, 1.0) * (sky_amb * 0.52 + sun_col * (0.20 + 0.80 * saturate(dot(n, sun_dir))) * shadow_vis);
        col = mix(col, foam_lit, foam * 0.92);
    }

    // 10. Atmospheric aerial perspective blending seamlessly into horizon sky
    let fog_t = smoothstep(30.0, 240.0, dist) * 0.54 + 0.13 * saturate(dist / 110.0);
    let horizon_sky = eval_sky(vec3f(-v.x, 0.001, -v.z), sun_dir, sun_col, t);
    col = mix(col, horizon_sky * 0.66, fog_t);

    // 11. ACES Filmic Tone Mapping + exact sRGB transfer
    col = aces_tonemap(col);
    return select(col * 12.92, 1.055 * pow(col, vec3f(1.0 / 2.4)) - 0.055, col > vec3f(0.0031308));
}

// Same local-space effect parameters as ssc_shade_mode_t and the NEON path.
fn effect(mode: u32, p: vec3f, c: vec3f, t: f32) -> vec4f {
    if mode==6u {
        let k = saturate(1.0-4.0*dot(p.xy,p.xy));
        return vec4f(c,k*k*k*k);
    }
    if mode==10u {
        let m = noise(vec2f(p.x*9.0,p.y*7.0-t*p.z));
        let n = noise(vec2f(p.x*21.0+3.0,p.y*15.0-t*p.z*1.7));
        let streak = smoothstep(0.42,0.9,m*0.6+n*0.5);
        let k = streak*0.85+0.12;
        let rgb = mix(vec3f(0.05,0.32,0.45)+vec3f(0.73,0.66,0.55)*k,vec3f(1),0.6*smoothstep(0.0,1.0,1.0-p.y*10.0));
        let fade = select(1.0,smoothstep(0.0,0.28,1.0-p.y),p.z>2.0);
        return vec4f(rgb,(0.5+0.45*streak)*smoothstep(0.0,0.2,min(p.x,1.0-p.x))*fade);
    }
    if mode==12u {
        let k = saturate(1.0-p.y*1.6);
        return vec4f(c,0.22*k*k);
    }
    if mode==11u {
        let d = length(p.xy)/0.085;
        let v = 0.5+0.5*sin(atan2(p.y,p.x)*3.0+18.0*d-5.0*t);
        return vec4f(vec3f(0.35,0.008,0.055)+vec3f(0.65,0.09,0.14)*v,saturate((1.0-d)*12.0));
    }
    let d = length(p.xz);
    if mode==14u {
        let v = 0.5+0.5*sin(380.0*d-5.0*t);
        return vec4f(0.055+0.17*v,0.44+0.33*v,0.78,saturate((0.095-d)*56.0));
    }
    if mode==9u { return vec4f(c,saturate((d-0.72)*4.0)*saturate((1.0-d)*18.0)); }
    let a = atan2(p.z,p.x);
    if mode==7u {
        let dash = sin(12.0*a+2.0*t);
        let ring = saturate(1.7-abs(d-0.67)*26.0);
        let marks = saturate(2.0-abs(d-0.9)*20.0)*saturate(1.0+dash*4.0);
        return vec4f(c,0.15+ring+1.35*marks);
    }
    let sweep = saturate(1.0-14.0*(1.0-cos(a-1.8*t)));
    let edge = saturate(1.45-abs(d-0.975)*44.0);
    return vec4f(c,edge*select(0.45,1.0,sin(a*60.0+2.0*t)>0)+d*(0.07+0.28*sweep));
}

@fragment fn shade(p: Pixel) -> @location(0) vec4f {
    let mode = u32(p.emission.w + 0.5);
    if mode == 15u {
        let c = shade_ocean(p);
        return vec4f(saturate(c.bgr), 1.0);
    }
    if mode == 16u {
        let sun_dir = select(normalize(vec3f(0.5, 0.35, -0.78)), normalize(g.directions[0].xyz), g.ground.w > 0.5);
        let sun_col = select(vec3f(1.2, 0.9, 0.6), g.colors[0].rgb, g.ground.w > 0.5);
        let dir = normalize(p.world - g.eye_time.xyz);
        var c = eval_sky(dir, sun_dir, sun_col, g.eye_time.w);
        c = aces_tonemap(c);
        c = select(c * 12.92, 1.055 * pow(c, vec3f(1.0 / 2.4)) - 0.055, c > vec3f(0.0031308));
        return vec4f(saturate(c.bgr), 1.0);
    }

    let flags = u32(p.params.w);
    let linear = (flags&2u)!=0u;
    let face = cross(dpdy(p.world),dpdx(p.world));
    let n = normalize(select(p.normal,face,(flags&4u)!=0u));
    var c = lighting(p,n,mode,linear);
    var alpha = p.color.a;
    if g.sky.w>0 && (flags&8u)!=0u {
        let vis = sample_shadow_pcf(p.world, 0.0004);
        let occlusion = 1.0 - vis;
        if mode==13u { alpha *= occlusion; } else { c *= 1.0-0.67*occlusion; }
    }
    if mode>=6u && mode!=13u {
        let fx = effect(mode,p.local,c,g.eye_time.w);
        c = fx.rgb;
        alpha *= fx.a;
    }
    if (flags&16u)!=0u {
        let size = vec2i(textureDimensions(albedo_map));
        let texel = min(vec2i(saturate(p.uv)*vec2f(size)), size-vec2i(1));
        c *= textureLoad(albedo_map,texel,0).bgr;
    }
    if linear {
        c = saturate(c);
        c = select(c*12.92,1.055*pow(c,vec3f(1.0/2.4))-0.055,c>vec3f(0.0031308));
    }
    return vec4f(saturate(c.bgr),saturate(alpha));
}

fn pixel(p: vec2i) -> vec4f { return textureLoad(image,p,0); }

fn resolve_sample(p: vec2i) -> vec4f {
    let x = vec2i(1,0);
    let y = vec2i(0,1);
    if g.viewport.z==2 {
        let q = 2*p;
        return 0.25*(pixel(q)+pixel(q+x)+pixel(q+y)+pixel(q+x+y));
    }
    let c = pixel(p);
    if any(p<vec2i(1)) || any(p+vec2i(1)>=vec2i(g.viewport.xy)) { return c; }
    let l = pixel(p-x)-c; let r = pixel(p+x)-c;
    let u = pixel(p-y)-c; let d = pixel(p+y)-c;
    let weights = vec4f(1,2,1,0);
    let a = select(r,l,abs(dot(l,weights))>abs(dot(r,weights)));
    let b = select(d,u,abs(dot(u,weights))>abs(dot(d,weights)));
    let dx = dot(a,weights); let dy = dot(b,weights);
    return select(c,c+0.1875*(a+b),dx*dy>0 && min(abs(dx),abs(dy))>=52.0/255.0);
}

@fragment fn resolve(@builtin(position) coord: vec4f) -> @location(0) vec4f {
    return resolve_sample(vec2i(coord.xy));
}

fn external_rgb(p: vec2i) -> vec3f {
    if g.viewport.z < 0.5 { return pixel(p).bgr; }
    return resolve_sample(p).bgr;
}

@fragment fn resolve_bgra(@builtin(position) coord: vec4f) -> @location(0) vec4f {
    return vec4f(external_rgb(vec2i(coord.xy)), 1.0);
}

@fragment fn resolve_overlay(@builtin(position) coord: vec4f) -> @location(0) vec4f {
    // The UI occupies the material slot only during the final full-screen pass.
    let uv = coord.xy / g.viewport.xy;
    let hud = textureLoad(albedo_map, vec2i(uv * vec2f(textureDimensions(albedo_map))), 0);
    if hud.a == 1.0 { return vec4f(hud.bgr, 1.0); }
    return vec4f(mix(external_rgb(vec2i(coord.xy)), hud.bgr, hud.a), 1.0);
}
