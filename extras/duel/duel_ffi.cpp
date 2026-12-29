#include <cuda_runtime_api.h>
#include "xla/ffi/api/ffi.h"

namespace ffi = xla::ffi;
using State = ffi::Buffer<ffi::DataType::S32, 2>;
using Tickets = ffi::Buffer<ffi::DataType::S32, 3>;
extern "C" int launch_ffi(const int*, const int*, int*, int, int, int, int, cudaStream_t);

static ffi::Error Duel(cudaStream_t stream, State state, Tickets actions, ffi::Result<State> out,
                       int32_t block, int32_t tile) {
    auto x = state.dimensions(), a = actions.dimensions(), y = out->dimensions();
    if (x[0] <= 0 || x[0] > INT32_MAX / 23 || x[1] != 23 || y[0] != x[0] || y[1] != x[1] ||
        a[0] <= 0 || a[0] > INT32_MAX / x[0] || a[1] != x[0] || a[2] != 2 ||
        (block != 32 && block != 64 && block != 128) || (tile != 0 && tile != 1)) {
        return ffi::Error::InvalidArgument("Invalid restricted duel arguments");
    }
    int err = launch_ffi(state.typed_data(), actions.typed_data(), out->typed_data(),
                         x[0], a[0], block, tile, stream);
    if (err) return ffi::Error::Internal(cudaGetErrorString(cudaError_t(err)));
    return ffi::Error::Success();
}
XLA_FFI_DEFINE_HANDLER_SYMBOL(SeerDuel, Duel,
    ffi::Ffi::Bind().Ctx<ffi::PlatformStream<cudaStream_t>>()
    .Arg<State>().Arg<Tickets>().Ret<State>().Attr<int32_t>("block").Attr<int32_t>("tile"));
