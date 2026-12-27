// Additional experimental paged layouts. Addresses and scales are in units of u32.
#ifdef KV_FIB
#define KV_KW 4u
const float fib[128] = float[128](
#include "fib.inc"
);
vec2 center(uint i) { return vec2(fib[2u*i], fib[2u*i+1u]); }
#elif defined(KV_TQNC)
#define KV_KW 5u
const float levels[8] = float[8](
#include "tq4.inc"
);
float level(uint q) { return (q < 8u ? 1.0 : -1.0) * levels[q & 7u]; }
#elif defined(KV_HQ8)
#define KV_KW 9u
#else
#define KV_KW 16u
#endif
#define KV_VW KV_KW

#ifdef TQ_WRITE
float component(bool isv, uint i) { return isv ? v[i] : k[i]; }
#ifdef KV_TQNC
uint tq_index(float x, float rms) {
    uint lo = 0u;
    for (uint step = 4u; step > 0u; step >>= 1u) {
        uint j = lo + step;
        if (abs(x) > (levels[j-1u] + levels[j]) * 0.5 * rms) lo = j;
    }
    return lo + (x < 0.0 ? 8u : 0u);
}
#endif
void write_block(bool isv, uint src, uint nvals, uint dst) {
#ifdef KV_FIB
    float energy = 0.0;
    for (uint i=0u; i<nvals; i++) {
        float x = component(isv, src+i);
        energy += x*x;
    }
    float norm = sqrt(energy);
    uvec2 low = uvec2(0u);
    uint high = 0u;
    for (uint j=0u; 2u*j<nvals; j++) {
        vec2 p = vec2(component(isv,src+2u*j), 2u*j+1u<nvals ? component(isv,src+2u*j+1u) : 0.0) / max(norm,1e-30);
        uint id = 0u;
        float best = 1e30;
        for (uint i=0u; i<64u; i++) {
            vec2 delta = p - center(i);
            float err = dot(delta,delta);
            if (err < best) { best = err; id = i; }
        }
        low[j>>3u] |= (id & 15u) << (4u*(j&7u));
        high |= (id>>4u) << (2u*j);
    }
    kv[dst] = low.x;
    kv[dst+1u] = low.y;
    kv[dst+2u] = high;
    kv[dst+3u] = floatBitsToUint(norm);
#elif defined(KV_TQNC)
    // vLLM turboquant_4bit_nc algorithm. Each random-access block repeats its head metadata.
    uint head = src - (src - (isv ? pc.v_off : pc.k_off)) % pc.head_dim;
    float bottom = 0.0, step_size = 0.0, rms = 0.0;
    if (isv) {
        bottom = v[head];
        float top = bottom;
        for (uint i=1u; i<pc.head_dim; i++) {
            bottom = min(bottom,v[head+i]);
            top = max(top,v[head+i]);
        }
        step_size = max(1e-8, (top-bottom)*(1.0/15.0));
        kv[dst+4u] = packHalf2x16(vec2(step_size,bottom));
    } else {
        float ss = 0.0;
        for (uint i=0u; i<pc.head_dim; i++) ss += k[head+i]*k[head+i];
        rms = sqrt(ss / float(pc.head_dim));
        float qq = 0.0;
        for (uint i=0u; i<pc.head_dim; i++) {
            float y = level(tq_index(k[head+i],rms));
            qq += y*y;
        }
        float norm = unpackHalf2x16(packHalf2x16(vec2(sqrt(ss),0.0))).x;
        kv[dst+4u] = floatBitsToUint(norm * inversesqrt(qq));
    }
    uvec4 codes = uvec4(0u);
    for (uint i=0u; i<nvals; i++) {
        uint q = isv ? uint(clamp(floor((v[src+i]-bottom)/step_size + 0.5),0.0,15.0)) : tq_index(k[src+i],rms);
        codes[i>>3u] |= q << (4u*(i&7u));
    }
    for (uint i=0u; i<4u; i++) kv[dst+i] = codes[i];
#elif defined(KV_HQ8)
    // Q8_0 bytes: f16 scale, 32 signed bytes. Two trailing bytes align the next block.
    float a = 0.0;
    for (uint i=0u; i<nvals; i++) a = max(a,abs(component(isv,src+i)));
    float scale = a / 127.0;
    uint word = packHalf2x16(vec2(scale,0.0));
    for (uint i=0u; i<32u; i++) {
        float x = i<nvals ? component(isv,src+i) : 0.0;
        uint q = uint(int(sign(x) * floor(abs(x) / max(scale,1e-30) + 0.5))) & 255u;
        word |= q << (8u*((i+2u)&3u));
        if ((i&3u)==1u) { kv[dst+(i>>2u)] = word; word = 0u; }
    }
    kv[dst+8u] = word;
#else
    for (uint i=0u; i<32u; i+=2u) {
        kv[dst+i/2u] = packHalf2x16(vec2(i<nvals ? component(isv,src+i) : 0.0,
                                         i+1u<nvals ? component(isv,src+i+1u) : 0.0));
    }
#endif
}
#else
vec2 extra_pair(uint base, uint pair, bool isv) {
    uint b = base + (pair>>4u)*KV_KW;
    uint j = pair&15u;
#ifdef KV_FIB
    uint low = (kv[b+(j>>3u)] >> (4u*(j&7u))) & 15u;
    uint high = (kv[b+2u] >> (2u*j)) & 3u;
    return center(low | (high << 4u)) * uintBitsToFloat(kv[b+3u]);
#elif defined(KV_TQNC)
    uint q = (kv[b+(j>>2u)] >> (8u*(j&3u))) & 255u;
    uint meta = kv[b+4u];
    if (isv) {
        vec2 sz = unpackHalf2x16(meta);
        return vec2(q&15u,q>>4u) * sz.x + sz.y;
    }
    return vec2(level(q&15u),level(q>>4u))*uintBitsToFloat(meta);
#elif defined(KV_HQ8)
    float scale = unpackHalf2x16(kv[b]).x;
    int word = int(kv[b+((j+1u)>>1u)]);
    int shift = int(((j+1u)&1u)*16u);
    return vec2(bitfieldExtract(word,shift,8),bitfieldExtract(word,shift+8,8))*scale;
#else
    return unpackHalf2x16(kv[b+j]);
#endif
}
vec4 extra_quad(uint base, uint w, bool isv) {
    return vec4(extra_pair(base,2u*w,isv),extra_pair(base,2u*w+1u,isv));
}
#endif
