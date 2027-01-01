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
    let w = mat4x4f(v.x,v.y,v.z,v.t) * vec4f(v.pos,1);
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
    let mode = u32(p.emission.w);
    let flags = u32(p.params.w);
    let linear = (flags&2u)!=0u;
    let face = cross(dpdy(p.world),dpdx(p.world));
    let n = normalize(select(p.normal,face,(flags&4u)!=0u));
    var c = lighting(p,n,mode,linear);
    var alpha = p.color.a;
    if g.sky.w>0 && (flags&8u)!=0u {
        let q = g.shadow*vec4f(p.world,1);
        let uv = q.xy*vec2f(0.5,-0.5)+0.5;
        var occlusion = 0.0;
        // The orthographic depth range fits casters, not receivers. A
        // receiver beyond the far plane still sees all blockers along its
        // ray. LessEqual at 1.0 leaves cleared texels fully lit.
        if all(abs(q.xy)<vec2f(1)) && q.z>0.0 {
            let reference = clamp(q.z-0.0004,0.0,1.0);
            occlusion = 1.0-textureSampleCompareLevel(shadow_map,shadow_sampler,uv,reference);
        }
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
@fragment fn resolve(@builtin(position) coord: vec4f) -> @location(0) vec4f {
    let p = vec2i(coord.xy);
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
