// Restricted 1v1 battle. Each CUDA lane advances one row of 23 state words.
#include <cuda_runtime.h>
#include <cstdint>

namespace {
using u64 = unsigned long long;
constexpr int W = 23;
constexpr u64 STEP = 0x9E3779B97F4A7C15ull;
__constant__ int dmg[7] = {31, 22, 17, 14, 12, 11, 10};

__device__ __forceinline__ int draw(u64& state, unsigned n) {
    u64 z = state += STEP;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    z ^= z >> 31;
    return __umulhi(unsigned(z >> 32), n);
}

__device__ __forceinline__ int mask(int a, int b) {
    return 2048 + (a > 0) + 2 * (b > 0);
}

template<bool debug, bool tiled>
__global__ void rollout(const int* __restrict__ initial, const int2* __restrict__ actions,
                        int* __restrict__ result, int* __restrict__ trace, int B, int T) {
    extern __shared__ int buf[];
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int lane = i % 32;
    // Full warps stage adjacent 32-word transactions. The 23-word stride
    // avoids bank conflicts. Partial warps use a direct scalar path.
    bool tile = tiled && i - lane + 32 <= B;
    if (i >= B) return;
    int base = (i - lane) * W + lane;
    int* tmp = buf + (threadIdx.x - lane) * W;
    if (tile) {
        #pragma unroll
        for (int k = 0; k < W; ++k) tmp[lane + 32*k] = initial[base + 32*k];
        __syncwarp();
    }
    int r[W];
    #pragma unroll
    for (int k = 0; k < W; ++k) r[k] = tile ? tmp[W*lane + k] : initial[W*i + k];
    u64 rng = unsigned(r[17]) | (u64(unsigned(r[18])) << 32);
    for (int t = 0; t < T; ++t) {
        int2 ticket = actions[t*B+i];
        int x = unsigned(ticket.x) < 2 && ((r[19] >> ticket.x) & 1) ? ticket.x : 11;
        int y = unsigned(ticket.y) < 2 && ((r[20] >> ticket.y) & 1) ? ticket.y : 11;
        if (r[0] > 1) rng += STEP;
        bool sea = x == 0, book = x == 1;
        int lyrics = r[12];
        bool ahit = sea || (book && (r[7] != 0 || draw(rng, 10000) < 9500));
        int boost = sea ? (lyrics ? 1 : 2) : 0;
        r[7] = min(6, r[7] + boost);
        r[8] = min(6, r[8] + boost);
        r[9] = min(6, r[9] + boost + 2 * (book && ahit));
        r[11] = max(-6, r[11] - (book && ahit));
        int fixed = sea || (book && r[13] > 0) ? (2*r[1] < 571 ? 600 : 300) : 0;
        r[1] = min(571, r[1] + fixed);
        r[2] = max(0, r[2] - fixed);
        r[3] -= sea;
        r[4] -= book;

        bool wind = r[2] > 0 && y == 0, shell = r[2] > 0 && y == 1;
        bool hit = wind && draw(rng, 10000) < 9500;
        int roll = hit ? draw(rng, 39) + 217 : 0;
        bool crit = hit && draw(rng, 10000) < 625;
        if (crit) r[8] = 0;
        int raw = dmg[max(0, r[8])] * roll / 255 * (1 + crit);
        int taken = raw - raw * (15 * lyrics) / 100;
        r[1] = max(0, r[1] - taken);
        r[10] = min(6, r[10] + shell);
        r[5] -= wind;
        r[6] -= shell;
        r[12] += sea && !(wind || shell);
        r[13] = sea ? 3 : max(0, r[13] - 1);
        r[14] = sea ? 2 : max(0, r[14] - 1);
        r[15] = sea ? 2 : max(0, r[15] - 1);
        r[16] = lyrics > 0 && taken > 0 && r[10] > 0;
        bool done = r[1] == 0 || r[2] == 0 || r[0] == 49;
        int reward = (r[2] == 0) - (r[1] == 0);
        r[0] += !done;
        r[17] = int(rng);
        r[18] = int(rng >> 32);
        r[19] = mask(r[3], r[4]);
        r[20] = mask(r[5], r[6]);
        r[21] += done;
        r[22] += reward;
        if constexpr (debug) {
            int* d = trace + (t*B+i)*36;
            #pragma unroll
            for (int k = 0; k < 19; ++k) d[k] = r[k];
            d[19] = done ? 0 : r[19];
            d[20] = done ? 0 : r[20];
            d[21] = done;
            d[22] = reward;
            d[23] = x == 11;
            d[24] = x != 11;
            d[25] = (wind || shell) * (1 + (x != 11));
            d[26] = ahit;
            d[27] = hit || shell;
            d[28] = fixed;
            d[29] = taken;
            d[30] = crit;
            d[31] = roll;
            d[32] = lyrics;
            d[33] = (r[13]>0) + (r[14]>0) + (r[15]>0) + (r[16]>0);
            d[34] = x;
            d[35] = y;
        }
        if (done) {
            constexpr int opening[] = {1,571,537,5,40,35,40,0,0,0,0,0,0,0,0,0,0};
            #pragma unroll
            for (int k = 0; k < 17; ++k) r[k] = opening[k];
            r[19] = r[20] = 2051;
        }
    }
    if (tile) {
        #pragma unroll
        for (int k = 0; k < W; ++k) tmp[W*lane + k] = r[k];
        __syncwarp();
        #pragma unroll
        for (int k = 0; k < W; ++k) result[base + 32*k] = tmp[lane + 32*k];
    } else {
        #pragma unroll
        for (int k = 0; k < W; ++k) result[W*i+k] = r[k];
    }
}
}  // namespace

// The caller owns all buffers and the stream. A null trace requests only the final state.
extern "C" int launch_duel(const int* initial, const int2* actions, int* result, int* trace,
                           int B, int T, cudaStream_t stream) {
    if (!initial || !actions || !result || B <= 0 || T <= 0 ||
        B > INT32_MAX / 36 / T || reinterpret_cast<uintptr_t>(actions) % alignof(int2)) {
        return cudaErrorInvalidValue;
    }
    constexpr int block = 64;
    int grid = (B + block - 1) / block;
    if (trace) {
        rollout<true, false><<<grid, block, 0, stream>>>(initial, actions, result, trace, B, T);
    } else {
        rollout<false, true><<<grid, block, W * block * sizeof(int), stream>>>(
            initial, actions, result, nullptr, B, T);
    }
    return cudaGetLastError();
}
