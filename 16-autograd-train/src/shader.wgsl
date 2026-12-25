struct TrainDims {
    batch: u32,
    in_dim: u32,
    hidden_dim: u32,
    out_dim: u32,
    lr: f32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

// 5 storage buffers total (well within WebGPU's 8 storage buffers/stage limit):
//   params / grads layout: [ w1 (in*hid) | b1 (hid) | w2 (hid*out) | b2 (out) ]
//   acts layout          : [ h (B*hid) | logits (B*out) | d_logits (B*out) | d_h (B*hid) | losses (B) ]
@group(0) @binding(0) var<uniform> dims: TrainDims;
@group(0) @binding(1) var<storage, read> x_in: array<f32>;
@group(0) @binding(2) var<storage, read> labels: array<u32>;
@group(0) @binding(3) var<storage, read_write> params: array<f32>;
@group(0) @binding(4) var<storage, read_write> grads: array<f32>;
@group(0) @binding(5) var<storage, read_write> acts: array<f32>;

fn off_w1() -> u32 { return 0u; }
fn off_b1() -> u32 { return dims.in_dim * dims.hidden_dim; }
fn off_w2() -> u32 { return off_b1() + dims.hidden_dim; }
fn off_b2() -> u32 { return off_w2() + dims.hidden_dim * dims.out_dim; }

fn off_h() -> u32 { return 0u; }
fn off_logits() -> u32 { return dims.batch * dims.hidden_dim; }
fn off_d_logits() -> u32 { return off_logits() + dims.batch * dims.out_dim; }
fn off_d_h() -> u32 { return off_d_logits() + dims.batch * dims.out_dim; }
fn off_losses() -> u32 { return off_d_h() + dims.batch * dims.hidden_dim; }

@compute @workgroup_size(16, 16, 1)
fn forward_l1(@builtin(global_invocation_id) gid: vec3<u32>) {
    let b = gid.y;
    let h = gid.x;
    if b >= dims.batch || h >= dims.hidden_dim {
        return;
    }
    var acc = params[off_b1() + h];
    let w1_base = off_w1();
    for (var i = 0u; i < dims.in_dim; i = i + 1u) {
        acc = acc + x_in[b * dims.in_dim + i] * params[w1_base + i * dims.hidden_dim + h];
    }
    acts[off_h() + b * dims.hidden_dim + h] = max(acc, 0.0);
}

@compute @workgroup_size(16, 16, 1)
fn forward_l2(@builtin(global_invocation_id) gid: vec3<u32>) {
    let b = gid.y;
    let c = gid.x;
    if b >= dims.batch || c >= dims.out_dim {
        return;
    }
    var acc = params[off_b2() + c];
    let h_base = off_h() + b * dims.hidden_dim;
    let w2_base = off_w2();
    for (var h = 0u; h < dims.hidden_dim; h = h + 1u) {
        acc = acc + acts[h_base + h] * params[w2_base + h * dims.out_dim + c];
    }
    acts[off_logits() + b * dims.out_dim + c] = acc;
}

@compute @workgroup_size(64)
fn softmax_ce_grad(@builtin(global_invocation_id) gid: vec3<u32>) {
    let b = gid.x;
    if b >= dims.batch {
        return;
    }
    let l_base = off_logits() + b * dims.out_dim;
    let dl_base = off_d_logits() + b * dims.out_dim;

    var max_v = acts[l_base];
    for (var c = 1u; c < dims.out_dim; c = c + 1u) {
        max_v = max(max_v, acts[l_base + c]);
    }
    var sum = 0.0;
    for (var c = 0u; c < dims.out_dim; c = c + 1u) {
        let e = exp(acts[l_base + c] - max_v);
        acts[dl_base + c] = e;
        sum = sum + e;
    }
    let target_cls = labels[b];
    let inv_b = 1.0 / f32(dims.batch);
    for (var c = 0u; c < dims.out_dim; c = c + 1u) {
        let p = acts[dl_base + c] / sum;
        if c == target_cls {
            acts[off_losses() + b] = -log(max(p, 1.0e-7));
            acts[dl_base + c] = (p - 1.0) * inv_b;
        } else {
            acts[dl_base + c] = p * inv_b;
        }
    }
}

@compute @workgroup_size(16, 16, 1)
fn backward_dw2(@builtin(global_invocation_id) gid: vec3<u32>) {
    let h = gid.y;
    let c = gid.x;
    if h >= dims.hidden_dim || c >= dims.out_dim {
        return;
    }
    var acc = 0.0;
    let h_off = off_h();
    let dl_off = off_d_logits();
    for (var b = 0u; b < dims.batch; b = b + 1u) {
        acc = acc + acts[h_off + b * dims.hidden_dim + h] * acts[dl_off + b * dims.out_dim + c];
    }
    grads[off_w2() + h * dims.out_dim + c] = acc;
}

@compute @workgroup_size(32)
fn backward_db2(@builtin(global_invocation_id) gid: vec3<u32>) {
    let c = gid.x;
    if c >= dims.out_dim {
        return;
    }
    var acc = 0.0;
    let dl_off = off_d_logits();
    for (var b = 0u; b < dims.batch; b = b + 1u) {
        acc = acc + acts[dl_off + b * dims.out_dim + c];
    }
    grads[off_b2() + c] = acc;
}

@compute @workgroup_size(16, 16, 1)
fn backward_dh(@builtin(global_invocation_id) gid: vec3<u32>) {
    let b = gid.y;
    let h = gid.x;
    if b >= dims.batch || h >= dims.hidden_dim {
        return;
    }
    if acts[off_h() + b * dims.hidden_dim + h] <= 0.0 {
        acts[off_d_h() + b * dims.hidden_dim + h] = 0.0;
        return;
    }
    var acc = 0.0;
    let dl_base = off_d_logits() + b * dims.out_dim;
    let w2_base = off_w2() + h * dims.out_dim;
    for (var c = 0u; c < dims.out_dim; c = c + 1u) {
        acc = acc + acts[dl_base + c] * params[w2_base + c];
    }
    acts[off_d_h() + b * dims.hidden_dim + h] = acc;
}

@compute @workgroup_size(16, 16, 1)
fn backward_dw1(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.y;
    let h = gid.x;
    if i >= dims.in_dim || h >= dims.hidden_dim {
        return;
    }
    var acc = 0.0;
    let dh_off = off_d_h();
    for (var b = 0u; b < dims.batch; b = b + 1u) {
        acc = acc + x_in[b * dims.in_dim + i] * acts[dh_off + b * dims.hidden_dim + h];
    }
    grads[off_w1() + i * dims.hidden_dim + h] = acc;
}

@compute @workgroup_size(32)
fn backward_db1(@builtin(global_invocation_id) gid: vec3<u32>) {
    let h = gid.x;
    if h >= dims.hidden_dim {
        return;
    }
    var acc = 0.0;
    let dh_off = off_d_h();
    for (var b = 0u; b < dims.batch; b = b + 1u) {
        acc = acc + acts[dh_off + b * dims.hidden_dim + h];
    }
    grads[off_b1() + h] = acc;
}

@compute @workgroup_size(64)
fn sgd_step(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if idx < arrayLength(&params) {
        params[idx] = params[idx] - dims.lr * grads[idx];
    }
}
