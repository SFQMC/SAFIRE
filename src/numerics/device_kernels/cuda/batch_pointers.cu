#include "numerics/device_kernels/cuda/launch.cuh"
#include "numerics/device_kernels/device_api.hpp"

namespace kernels::device
{

struct batch_pointers_fn
{
  std::complex<double>* base;
  long stride;
  std::complex<double>** out;

  __device__ void operator()(long i) const { out[i] = base + i * stride; }
};

void batch_pointers(std::complex<double>* base, long stride, long n, std::complex<double>** out)
{
  bulk(n, batch_pointers_fn{base, stride, out});
}

} // namespace kernels::device
