// pass 1: one partial per workgroup into scratch
@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read_write> partial: array<f32>;
var<workgroup> smem: array<f32, 256>;
@compute @workgroup_size(256)
fn pass1(@builtin(global_invocation_id) gid: vec3<u32>,
         @builtin(local_invocation_id) lid: vec3<u32>,
         @builtin(workgroup_id) wid: vec3<u32>) {
    var acc: f32 = 0.0;
    var i: u32 = gid.x;
    let stride: u32 = 256u * arrayLength(&partial);
    loop { if (i >= arrayLength(&x)) { break; } acc = acc + x[i]; i = i + stride; }
    smem[lid.x] = acc;
    workgroupBarrier();
    for (var s: u32 = 128u; s > 0u; s = s >> 1u) {
        if (lid.x < s) { smem[lid.x] = smem[lid.x] + smem[lid.x + s]; }
        workgroupBarrier();
    }
    if (lid.x == 0u) { partial[wid.x] = smem[0]; }
}
// pass 2: reduce the partials in a single workgroup and broadcast
@compute @workgroup_size(256)
fn pass2(@builtin(local_invocation_id) lid: vec3<u32>) {
    var acc: f32 = 0.0;
    for (var i: u32 = lid.x; i < arrayLength(&partial); i = i + 256u) { acc = acc + partial[i]; }
    smem[lid.x] = acc;
    workgroupBarrier();
    for (var s: u32 = 128u; s > 0u; s = s >> 1u) {
        if (lid.x < s) { smem[lid.x] = smem[lid.x] + smem[lid.x + s]; }
        workgroupBarrier();
    }
    if (lid.x == 0u) { partial[0] = smem[0]; }
}
