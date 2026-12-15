// Compute downsample stage for backdrop blur: averages 2x2 (5-tap Dual Kawase),
// 4x4, 8x8, or 16x16 source texels directly into a packed f16 storage buffer.
// `cs_down16` does the 16x16 case, the one every blur that matters takes.

struct ComputeDownParams {
    uv_origin: vec2<f32>,
    uv_scale: vec2<f32>,
    min_uv: vec2<f32>,
    max_uv: vec2<f32>,
    step_uv: vec2<f32>,
    out_size: vec2<u32>,
    factor: u32,
    buf_offset: u32,
    _pad0: u32,
    _pad1: u32,
}

@group(0) @binding(0) var<uniform> down_params: ComputeDownParams;
@group(0) @binding(1) var t_source: texture_2d<f32>;
@group(0) @binding(2) var s_source: sampler;
@group(0) @binding(3) var<storage, read_write> down_out: array<vec2<u32>>;

fn read_down(uv: vec2<f32>) -> vec4<f32> {
    return textureSampleLevel(
        t_source,
        s_source,
        clamp(uv, down_params.min_uv, down_params.max_uv),
        0.0,
    );
}

fn pack_rgba16f(v: vec4<f32>) -> vec2<u32> {
    return vec2<u32>(pack2x16float(v.xy), pack2x16float(v.zw));
}

@compute @workgroup_size(8, 8, 1)
fn cs_down(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= down_params.out_size.x || gid.y >= down_params.out_size.y) {
        return;
    }
    let pos = vec2<f32>(f32(gid.x) + 0.5, f32(gid.y) + 0.5);
    let uv = down_params.uv_origin + pos * down_params.uv_scale;
    let d = down_params.step_uv;
    var color = vec4<f32>(0.0);
    if (down_params.factor == 16u) {
        for (var yi = 0; yi < 8; yi += 1) {
            let oy = (f32(yi) * 2.0 - 7.0) * d.y;
            for (var xi = 0; xi < 8; xi += 1) {
                let ox = (f32(xi) * 2.0 - 7.0) * d.x;
                color += read_down(uv + vec2<f32>(ox, oy));
            }
        }
        color *= 0.015625;
    } else if (down_params.factor == 8u) {
        for (var yi = 0; yi < 4; yi += 1) {
            let oy = (f32(yi) * 2.0 - 3.0) * d.y;
            for (var xi = 0; xi < 4; xi += 1) {
                let ox = (f32(xi) * 2.0 - 3.0) * d.x;
                color += read_down(uv + vec2<f32>(ox, oy));
            }
        }
        color *= 0.0625;
    } else if (down_params.factor == 4u) {
        color = (read_down(uv + vec2<f32>(-d.x, -d.y))
            + read_down(uv + vec2<f32>(d.x, -d.y))
            + read_down(uv + vec2<f32>(-d.x, d.y))
            + read_down(uv + vec2<f32>(d.x, d.y))) * 0.25;
    } else {
        color = (read_down(uv) * 4.0
            + read_down(uv + vec2<f32>(-d.x, -d.y))
            + read_down(uv + vec2<f32>(d.x, -d.y))
            + read_down(uv + vec2<f32>(-d.x, d.y))
            + read_down(uv + vec2<f32>(d.x, d.y))) * 0.125;
    }
    let idx = down_params.buf_offset + gid.y * down_params.out_size.x + gid.x;
    down_out[idx] = pack_rgba16f(color);
}

/// Each thread's sum of a 4x4 square of the frame, for `cs_down16`.
var<workgroup> down16_sums: array<vec4<f32>, 256>;

// Averages 16x16 source texels, as `cs_down` does with factor 16, with
// neighbouring threads on neighbouring texels. A 16x16 workgroup covers 64x64
// texels and makes 4x4 outputs: each thread samples one 4x4 square (four
// bilinear taps), and 16 threads' squares make one output. In `cs_down` each
// thread read its own 16x16 block, so the lanes of a wave sampled 16 texels
// apart and every tap of the wave missed the cache: on an Adreno 722 the
// blur under a sheet took 0.95 ms there.
@compute @workgroup_size(16, 16, 1)
fn cs_down16(
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(local_invocation_id) local: vec3<u32>,
) {
    let square = local.xy % 4u;
    let out = group.xy * 4u + local.xy / 4u;
    let center = down_params.uv_origin + (vec2<f32>(out) + 0.5) * down_params.uv_scale;
    let d = down_params.step_uv;
    // The square's taps are those of `cs_down` at -7 + 4 * square and the
    // next one, two texels on, in each axis.
    let uv = center + (vec2<f32>(square) * 4.0 - 7.0) * d;
    let sum = read_down(uv)
        + read_down(uv + vec2<f32>(2.0 * d.x, 0.0))
        + read_down(uv + vec2<f32>(0.0, 2.0 * d.y))
        + read_down(uv + 2.0 * d);
    down16_sums[local.y * 16u + local.x] = sum;
    workgroupBarrier();
    if (any(square != vec2<u32>(0u))
        || out.x >= down_params.out_size.x
        || out.y >= down_params.out_size.y) {
        return;
    }
    var color = vec4<f32>(0.0);
    for (var y = 0u; y < 4u; y += 1u) {
        for (var x = 0u; x < 4u; x += 1u) {
            color += down16_sums[(local.y + y) * 16u + local.x + x];
        }
    }
    let idx = down_params.buf_offset + out.y * down_params.out_size.x + out.x;
    down_out[idx] = pack_rgba16f(color * 0.015625);
}
