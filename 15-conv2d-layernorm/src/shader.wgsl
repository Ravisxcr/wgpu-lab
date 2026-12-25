struct ConvParams {
    n: u32,
    c_in: u32,
    h: u32,
    w: u32,
    c_out: u32,
    k: u32,
    pad: u32,
    _pad: u32,
}

@group(0) @binding(0)
var<uniform> conv_p: ConvParams;

@group(0) @binding(1)
var<storage, read> conv_in: array<f32>;

@group(0) @binding(2)
var<storage, read> conv_w: array<f32>;

@group(0) @binding(3)
var<storage, read> conv_b: array<f32>;

@group(0) @binding(4)
var<storage, read_write> conv_out: array<f32>;

@compute @workgroup_size(8, 8, 1)
fn conv2d(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let ox = global_id.x;
    let oy = global_id.y;
    let nc = global_id.z;
    if ox >= conv_p.w || oy >= conv_p.h || nc >= conv_p.n * conv_p.c_out {
        return;
    }

    let batch = nc / conv_p.c_out;
    let oc = nc % conv_p.c_out;
    var acc = conv_b[oc];

    for (var ic = 0u; ic < conv_p.c_in; ic = ic + 1u) {
        for (var ky = 0u; ky < conv_p.k; ky = ky + 1u) {
            let iy_s = i32(oy + ky) - i32(conv_p.pad);
            if iy_s < 0 || iy_s >= i32(conv_p.h) {
                continue;
            }
            let iy = u32(iy_s);

            for (var kx = 0u; kx < conv_p.k; kx = kx + 1u) {
                let ix_s = i32(ox + kx) - i32(conv_p.pad);
                if ix_s < 0 || ix_s >= i32(conv_p.w) {
                    continue;
                }
                let ix = u32(ix_s);

                let in_idx = ((batch * conv_p.c_in + ic) * conv_p.h + iy) * conv_p.w + ix;
                let w_idx = ((oc * conv_p.c_in + ic) * conv_p.k + ky) * conv_p.k + kx;
                acc = acc + conv_in[in_idx] * conv_w[w_idx];
            }
        }
    }

    let out_idx = ((batch * conv_p.c_out + oc) * conv_p.h + oy) * conv_p.w + ox;
    conv_out[out_idx] = acc;
}

// --- LayerNorm (one workgroup per row, 256 columns) ---

struct NormParams {
    rows: u32,
    cols: u32,
    eps: f32,
    _pad: u32,
}

@group(0) @binding(0)
var<uniform> norm_p: NormParams;

@group(0) @binding(1)
var<storage, read> norm_in: array<f32>;

@group(0) @binding(2)
var<storage, read> gamma: array<f32>;

@group(0) @binding(3)
var<storage, read> beta: array<f32>;

@group(0) @binding(4)
var<storage, read_write> norm_out: array<f32>;

var<workgroup> smem: array<f32, 256>;

@compute @workgroup_size(256)
fn layer_norm(
    @builtin(local_invocation_id) local_id: vec3<u32>,
    @builtin(workgroup_id) group_id: vec3<u32>,
) {
    let row = group_id.x;
    if row >= norm_p.rows {
        return;
    }

    let lid = local_id.x;
    let in_bounds = lid < norm_p.cols;
    let base = row * norm_p.cols;
    let x = select(0.0, norm_in[base + lid], in_bounds);

    // 1. Mean
    smem[lid] = x;
    workgroupBarrier();
    for (var s = 128u; s > 0u; s = s >> 1u) {
        if lid < s {
            smem[lid] = smem[lid] + smem[lid + s];
        }
        workgroupBarrier();
    }
    let mean = smem[0] / f32(norm_p.cols);
    workgroupBarrier();

    // 2. Variance
    let diff = select(0.0, x - mean, in_bounds);
    smem[lid] = diff * diff;
    workgroupBarrier();
    for (var s = 128u; s > 0u; s = s >> 1u) {
        if lid < s {
            smem[lid] = smem[lid] + smem[lid + s];
        }
        workgroupBarrier();
    }
    let inv_std = inverseSqrt(smem[0] / f32(norm_p.cols) + norm_p.eps);

    // 3. Normalize + affine
    if in_bounds {
        norm_out[base + lid] = diff * inv_std * gamma[lid] + beta[lid];
    }
}
