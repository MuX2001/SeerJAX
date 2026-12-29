// Instantiate the exact standalone kernels, enqueue on the XLA stream and
// return without host synchronization. Inputs and outputs belong to XLA.
#include "duel.cu"

extern "C" int launch_ffi(const int* x, const int* acts, int* out, int n, int t,
                          int block, int tile, cudaStream_t stream) {
    int grid = (n + block - 1) / block;
    auto tickets = reinterpret_cast<const int2*>(acts);
    if (tile) {
        rollout<false, true><<<grid, block, W * block * sizeof(int), stream>>>(
            x, tickets, out, nullptr, n, t);
    } else {
        rollout<false, false><<<grid, block, 0, stream>>>(x, tickets, out, nullptr, n, t);
    }
    return cudaGetLastError();
}
