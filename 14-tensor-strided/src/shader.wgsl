struct TensorDesc {
    shape: vec4<u32>,
    strides: vec4<u32>,
    offset: u32,
    ndim: u32,
    total_elems: u32,
    _pad: u32,
}

struct BinaryParams {
    a: TensorDesc,
    b: TensorDesc,
    out: TensorDesc,
}

@group(0) @binding(0)
var<uniform> params: BinaryParams;

@group(0) @binding(1)
var<storage, read> buf_a: array<f32>;

@group(0) @binding(2)
var<storage, read> buf_b: array<f32>;

@group(0) @binding(3)
var<storage, read_write> buf_out: array<f32>;

// Converts a flat logical index into a physical storage index using arbitrary strides.
fn physical_index(linear_idx: u32, desc: TensorDesc) -> u32 {
    var rem = linear_idx;
    var phys = desc.offset;

    // Decode from innermost dimension to outermost
    var coord = array<u32, 4>(0u, 0u, 0u, 0u);
    for (var d_rev = 0u; d_rev < desc.ndim; d_rev = d_rev + 1u) {
        let d = desc.ndim - 1u - d_rev;
        let dim = desc.shape[d];
        coord[d] = rem % dim;
        rem = rem / dim;
    }

    for (var d = 0u; d < desc.ndim; d = d + 1u) {
        phys = phys + coord[d] * desc.strides[d];
    }
    return phys;
}

@compute @workgroup_size(256)
fn strided_add(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let idx = global_id.x;
    if idx >= params.out.total_elems {
        return;
    }

    let idx_a = physical_index(idx, params.a);
    let idx_b = physical_index(idx, params.b);
    let idx_out = physical_index(idx, params.out);
    buf_out[idx_out] = buf_a[idx_a] + buf_b[idx_b];
}
