// TurboQuant-MSE, Gaussian Lloyd-Max codebooks (arXiv:2504.19874, section 3.1).
// A rotated block contains 32 sign bits, one or two magnitude words, and its RMS.
// Separate sign and magnitude planes keep every pair / quad inside one magnitude word.
#define KV_KW 4u
#ifdef KV_V2
#define KV_VW 3u
#else
#define KV_VW 4u
#endif

#ifdef TQ_WRITE
void write_block(bool isv, uint src, uint nvals, uint dst) {
    bool two = isv && KV_VW == 3u;
    float ss = 0.0;
    for (uint i = 0u; i < nvals; ++i) {
        float x = isv ? v[src + i] : k[src + i];
        ss += x * x;
    }
    float rms = sqrt(ss / float(nvals));
    uint neg = 0u;
    uvec2 mag = uvec2(0u);
    for (uint i = 0u; i < nvals; ++i) {
        float x = isv ? v[src + i] : k[src + i];
        neg |= uint(x < 0.0) << i;
        float a = abs(x);
        if (two) {
            mag.x |= uint(a > 0.98159882 * rms) << i;
        } else {
            uint m = uint(a > 0.50054973 * rms) + uint(a > 1.04995728 * rms) + uint(a > 1.74792749 * rms);
            mag[i >> 4u] |= m << (2u * (i & 15u));
        }
    }
    kv[dst] = neg;
    kv[dst + 1u] = mag.x;
    if (!two) kv[dst + 2u] = mag.y;
    kv[dst + (two ? 2u : 3u)] = floatBitsToUint(rms);
}
#else
vec2 tq_pair(uint base, uint pair, uint words) {
    uint b = base + (pair >> 4u) * words;
    uint i = (pair & 15u) * 2u;
    uint neg = kv[b] >> i;
    vec2 sign_scale = vec2((neg & 1u) == 0u ? 1.0 : -1.0, (neg & 2u) == 0u ? 1.0 : -1.0)
                    * uintBitsToFloat(kv[b + words - 1u]);
    if (words == 3u) {
        uint m = kv[b + 1u] >> i;
        const vec2 levels = vec2(0.45278003, 1.51041761);
        return vec2(levels[m & 1u], levels[(m >> 1u) & 1u]) * sign_scale;
    }
    uint m = kv[b + 1u + (i >> 4u)] >> (2u * (i & 15u));
    const vec4 levels = vec4(0.24509418, 0.75600528, 1.34390928, 2.15194570);
    return vec2(levels[m & 3u], levels[(m >> 2u) & 3u]) * sign_scale;
}

vec4 tq_quad(uint base, uint w, uint words) {
    return vec4(tq_pair(base, 2u * w, words), tq_pair(base, 2u * w + 1u, words));
}
#endif
