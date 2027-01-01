// Only for order-independent instances. Keep Instance identical to lib.rs.
struct Instance {
    model: mat4x4f, color: vec4f, emission: vec4f, params: vec4f,
}
struct Frustum {
    vp: mat4x4f, lo: vec4f, hi: vec4f, counts: vec4u,
}
struct Indexed {
    index_count: u32, instance_count: atomic<u32>,
    first_index: u32, base_vertex: i32, first_instance: u32,
}
@group(0) @binding(0) var<uniform> f: Frustum;
@group(0) @binding(1) var<storage, read> source: array<Instance>;
@group(0) @binding(2) var<storage, read_write> visible: array<Instance>;
@group(0) @binding(3) var<storage, read_write> args: Indexed;

@compute @workgroup_size(64)
fn compact(@builtin(global_invocation_id) id: vec3u) {
    if id.x >= f.counts.x { return; }
    let m = f.vp * source[id.x].model;
    // Project the AABB center and absolute half extents onto clip planes.
    let center = m * ((f.hi + f.lo) * 0.5);
    let size = (f.hi.xyz - f.lo.xyz) * 0.5;
    let x = m[0] * size.x;
    let y = m[1] * size.y;
    let z = m[2] * size.z;
    let a = abs(x.www+x.xyz) + abs(y.www+y.xyz) + abs(z.www+z.xyz);
    let b = abs(x.www-x.xyz) + abs(y.www-y.xyz) + abs(z.www-z.xyz);
    if any(center.www + center.xyz < -a) || any(center.www - center.xyz < -b) { return; }
    let slot = atomicAdd(&args.instance_count, 1u);
    visible[slot] = source[id.x];
}
