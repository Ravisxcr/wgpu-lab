@group(0) @binding(0)
var<storage, read_write> data: array<f32>;

@compute @workgroup_size(256)
fn pass_scale(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let idx = global_id.x;
    if idx < arrayLength(&data) {
        data[idx] = data[idx] * 1.001 + 0.25;
    }
}

@compute @workgroup_size(256)
fn pass_trig_chain(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let idx = global_id.x;
    if idx < arrayLength(&data) {
        var x = data[idx];
        for (var i = 0u; i < 8u; i = i + 1u) {
            x = sin(x) * 0.5 + cos(x) * 0.5;
        }
        data[idx] = x;
    }
}

@compute @workgroup_size(256)
fn pass_heavy_fma(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let idx = global_id.x;
    if idx < arrayLength(&data) {
        var x = data[idx];
        for (var i = 0u; i < 64u; i = i + 1u) {
            x = x * 0.9995 + 0.0005;
        }
        data[idx] = x;
    }
}
