struct LayerDims {
    batch: u32,
    in_dim: u32,
    out_dim: u32,
    apply_relu: u32,
}

@group(0) @binding(0)
var<uniform> dims: LayerDims;

@group(0) @binding(1)
var<storage, read> x_in: array<f32>;

@group(0) @binding(2)
var<storage, read> weights: array<f32>;

@group(0) @binding(3)
var<storage, read> bias: array<f32>;

@group(0) @binding(4)
var<storage, read_write> y_out: array<f32>;

@compute @workgroup_size(16, 16, 1)
fn linear_forward(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let b = global_id.y;
    let o = global_id.x;
    if b >= dims.batch || o >= dims.out_dim {
        return;
    }

    var acc = bias[o];
    for (var i = 0u; i < dims.in_dim; i = i + 1u) {
        acc = acc + x_in[b * dims.in_dim + i] * weights[i * dims.out_dim + o];
    }
    if dims.apply_relu != 0u {
        acc = max(acc, 0.0);
    }
    y_out[b * dims.out_dim + o] = acc;
}

@group(0) @binding(0)
var<uniform> sm_dims: LayerDims;

@group(0) @binding(1)
var<storage, read> logits: array<f32>;

@group(0) @binding(2)
var<storage, read_write> probs: array<f32>;

@compute @workgroup_size(64, 1, 1)
fn softmax_forward(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let b = global_id.x;
    if b >= sm_dims.batch {
        return;
    }

    let c_count = sm_dims.out_dim;
    let base = b * c_count;

    var max_val = logits[base];
    for (var c = 1u; c < c_count; c = c + 1u) {
        max_val = max(max_val, logits[base + c]);
    }

    var sum = 0.0;
    for (var c = 0u; c < c_count; c = c + 1u) {
        let e = exp(logits[base + c] - max_val);
        probs[base + c] = e;
        sum = sum + e;
    }

    for (var c = 0u; c < c_count; c = c + 1u) {
        probs[base + c] = probs[base + c] / sum;
    }
}
