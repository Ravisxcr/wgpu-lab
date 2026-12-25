struct Params {
    len: u32,
    rows: u32,
    cols: u32,
    _pad: u32,
}

@group(0) @binding(0)
var<uniform> params: Params;

@group(0) @binding(1)
var<storage, read> input_buf: array<f32>;

@group(0) @binding(2)
var<storage, read_write> output_buf: array<f32>;

var<workgroup> shared_data: array<f32, 256>;

@compute @workgroup_size(256)
fn reduce_sum(
    @builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>,
    @builtin(workgroup_id) group_id: vec3<u32>,
) {
    let lid = local_id.x;
    let gid = global_id.x;

    shared_data[lid] = select(0.0, input_buf[gid], gid < params.len);
    workgroupBarrier();

    for (var stride = 128u; stride > 0u; stride = stride >> 1u) {
        if lid < stride {
            shared_data[lid] = shared_data[lid] + shared_data[lid + stride];
        }
        workgroupBarrier();
    }

    if lid == 0u {
        output_buf[group_id.x] = shared_data[0];
    }
}

@compute @workgroup_size(256)
fn relu(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let idx = global_id.x;
    if idx < params.len {
        output_buf[idx] = max(input_buf[idx], 0.0);
    }
}

@compute @workgroup_size(256)
fn gelu(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let idx = global_id.x;
    if idx < params.len {
        let x = input_buf[idx];
        let inner = clamp(0.79788456 * (x + 0.044715 * x * x * x), -15.0, 15.0);
        output_buf[idx] = 0.5 * x * (1.0 + tanh(inner));
    }
}

// One workgroup per row; supports up to 256 columns per row.
@compute @workgroup_size(256)
fn softmax_rows(
    @builtin(local_invocation_id) local_id: vec3<u32>,
    @builtin(workgroup_id) group_id: vec3<u32>,
) {
    let row = group_id.x;
    if row >= params.rows {
        return;
    }

    let lid = local_id.x;
    let base = row * params.cols;
    let in_bounds = lid < params.cols;
    let val = select(-1.0e30, input_buf[base + lid], in_bounds);

    // 1. Parallel max reduction for numerical stability
    shared_data[lid] = val;
    workgroupBarrier();

    for (var stride = 128u; stride > 0u; stride = stride >> 1u) {
        if lid < stride {
            shared_data[lid] = max(shared_data[lid], shared_data[lid + stride]);
        }
        workgroupBarrier();
    }
    let row_max = shared_data[0];
    workgroupBarrier();

    // 2. Exponentiate shifted values & parallel sum reduction
    let exp_val = select(0.0, exp(val - row_max), in_bounds);
    shared_data[lid] = exp_val;
    workgroupBarrier();

    for (var stride = 128u; stride > 0u; stride = stride >> 1u) {
        if lid < stride {
            shared_data[lid] = shared_data[lid] + shared_data[lid + stride];
        }
        workgroupBarrier();
    }
    let row_sum = shared_data[0];

    // 3. Normalize
    if in_bounds {
        output_buf[base + lid] = exp_val / row_sum;
    }
}
