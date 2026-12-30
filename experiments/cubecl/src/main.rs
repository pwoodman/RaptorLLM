//! Standalone synthetic Q4_K comparison. No application dependency or model loader.
use cubecl::prelude::*;
use raptor_vk::{VkContext, WType};
use std::time::Instant;

// Each unit computes one output. Scales in this fixture are positive normal
// binary16 values. Subnormal, negative and exceptional inputs are out of scope.
#[cube]
fn positive_half(bits: u32) -> f32 {
    f32::reinterpret(((bits & 32767u32) << 13u32) + 939524096u32)
}

#[cube(launch)]
fn packed_q4(w: &[u32], x: &[f32], y: &mut [f32], #[comptime] k: usize, #[comptime] m: usize) {
    let i = ABSOLUTE_POS;
    if i >= y.len() {
        terminate!();
    }
    let row = i % m;
    let token = i / m;
    let mut acc = 0.0f32;
    for block in 0..k / 256 {
        let base = (row * (k / 256) + block) * 36;
        let header = w[base];
        let d = positive_half(header);
        let minimum = positive_half(header >> 16u32);
        for j in 0..8usize {
            let shift = u32::cast_from(j % 4) * 8u32;
            let a = (w[base + 1] >> shift) & 255u32;
            let b = (w[base + 2] >> shift) & 255u32;
            let c = (w[base + 3] >> shift) & 255u32;
            let scale = if j < 4 { a & 63u32 } else { ((a >> 6u32) << 4u32) | (c & 15u32) };
            let bias = if j < 4 { b & 63u32 } else { ((b >> 6u32) << 4u32) | (c >> 4u32) };
            let ds = d * f32::cast_from(scale);
            let ms = minimum * f32::cast_from(bias);
            for word in 0..8usize {
                let q = w[base + 4 + (j / 2) * 8 + word] >> (u32::cast_from(j % 2) * 4u32);
                #[unroll]
                for byte in 0..4usize {
                    let v = (q >> (u32::cast_from(byte) * 8u32)) & 15u32;
                    let col = block * 256 + j * 32 + word * 4 + byte;
                    acc += (ds * f32::cast_from(v) - ms) * x[token * k + col];
                }
            }
        }
    }
    y[i] = acc;
}

fn main() {
    let vk = VkContext::new().unwrap();
    let client = cubecl::Device::Wgpu(Default::default()).client();
    let id = &client.properties().identity;
    println!("Vulkan {} CubeCL {id:?}", vk.device_name());
    assert_eq!(id.name.trim(), vk.device_name().trim(), "different adapters");
    let (k, m) = (1024usize, 1024usize);
    let mut seed = 21u32;
    let mut next = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        seed
    };
    let mut weights: Vec<u32> = (0..k / 256 * m * 36).map(|_| next()).collect();
    for block in weights.chunks_exact_mut(36) {
        // Vary the header scales, keeping all sums exact multiples of 1/256.
        block[0] = if next() >> 31 == 0 { 0x2000_1c00 } else { 0x1c00_2000 };
        for word in &mut block[1..4] {
            *word &= 0x7777_7777;
        }
    }
    let w = vk.create_device_buffer_from_slice(bytemuck::cast_slice(&weights)).unwrap();
    let cw = client.create_from_slice(bytemuck::cast_slice(&weights));
    for batch in [3usize, 64] {
        // Every 32-value block has max abs 127. The engine's Q8 activation
        // quantizer therefore reproduces the fixture exactly with scale one.
        let input: Vec<f32> = (0..batch * k)
            .map(|i| if i % 32 == 0 { 127.0 } else { ((next() >> 28) as i32 - 8) as f32 })
            .collect();
        let x = vk.create_device_buffer_from_slice(bytemuck::cast_slice(&input)).unwrap();
        vk.upload_flush();
        let n = batch * m;
        let y = vk.create_device_buffer((n * 4) as u64).unwrap();
        let cx = client.create_from_slice(bytemuck::cast_slice(&input));
        let cy = client.empty(n * 4);
        let run = |width: u32, repeats: usize| {
            let mut result = vec![0.0f32; n];
            let start = Instant::now();
            if width == 0 {
                let mut rec = vk.begin();
                for _ in 0..repeats {
                    rec.qmm(WType::Q4K, &w, 0, &x, 0, &y, 0, k as u32, m as u32, batch as u32);
                    rec.barrier();
                }
                rec.finish_and_wait().unwrap();
                vk.download(&y, 0, bytemuck::cast_slice_mut(&mut result)).unwrap();
            } else {
                for _ in 0..repeats {
                    // SAFETY: buffer lengths are in elements, all are contiguous
                    // 32-bit scalar arrays and output has no input aliases.
                    unsafe {
                        packed_q4::launch(
                            &client,
                            CubeCount::Static((n as u32).div_ceil(width), 1, 1),
                            CubeDim::new_1d(width),
                            BufferArg::from_raw_parts(cw.clone(), weights.len()),
                            BufferArg::from_raw_parts(cx.clone(), input.len()),
                            BufferArg::from_raw_parts(cy.clone(), n),
                            k,
                            m,
                        );
                    }
                }
                let bytes = client.read_one(cy.clone()).unwrap();
                result.copy_from_slice(f32::from_bytes(&bytes));
            }
            (result, start.elapsed().as_secs_f64() * 1e6 / repeats as f64)
        };
        let reference = run(0, 1).0;
        assert!(reference.iter().all(|v| v.is_finite()) && reference.iter().any(|v| *v != 0.0));
        for width in [64, 128, 256] {
            let check = |w, count| {
                let (values, us) = run(w, count);
                for (i, (a, b)) in values.iter().zip(&reference).enumerate() {
                    assert_eq!(a.to_bits(), b.to_bits(), "batch {batch}, width {w}, i {i}: {a} vs {b}");
                }
                us
            };
            check(width, 1);
            let abba = [0, width, width, 0].map(|w| check(w, 10));
            println!("Q4_K {m}x{k} batch {batch} width {width} exact {n} ABBA us {abba:.2?}");
        }
    }
}
