/**
 * ==========================================================================
 * CoQuí: Correlated Quantum ínterface
 *
 * Copyright (c) 2022-2025 Simons Foundation & The CoQuí developer team
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 * 
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 * ==========================================================================
 */


////////////////////////////////////////////////////////////////////////////////
////////////////////////////////////////////////////////////////////////////////

#pragma once

#if defined(ENABLE_CUDA)
#include "CUDA/cuda_init.h"
#endif

// you can put __host__ or __device__ without guarding them
#ifndef __host__
#define __host__
#endif
#ifndef __device__
#define __device__
#endif

#include "config.h"
#include "nda/nda.hpp"


namespace sfqmc {
namespace arch
{
  void init(bool use_gpu);
  void check_device_configuration();
  // waits for all device work; does nothing unless init set up a device for this run
  void device_synchronize();
}
}

