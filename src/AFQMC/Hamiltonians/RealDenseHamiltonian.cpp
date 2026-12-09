////////////////////////////////////////////////////////////////////////////////
// This file is distributed under the Apache License, Version 2.0 License.
// See LICENSE file in top directory for details.
//
// Copyright (c) 2021-2025 The Simons Foundation, Inc.
//
// You may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//      http://www.apache.org/licenses/LICENSE-2.0
//
// This file includes portions derived from work licensed under the
// University of Illinois/NCSA Open Source License. See the NOTICE file
// and LICENSES/NCSA.txt for details.
////////////////////////////////////////////////////////////////////////////////

#include <cstdlib>
#include <algorithm>
#include <complex>
#include <iostream>
#include <fstream>
#include <iomanip>
#include <map>
#include <utility>
#include <vector>
#include <numeric>
#include <functional>

#include "config.h"
#include "AFQMC/config.h"
#include "utilities/check.hpp"
#include "utilities/check_shape.hpp"
#include "utilities/h5_utils.hpp"
#include "utilities/Timer.hpp"
#include "numerics/nda_functions.hpp"

#include "nda/h5.hpp"
#include "nda/tensor.hpp"
#include <hdf5.h>
#include <hdf5_hl.h>

#include "numerics/sparse/sparse.hpp"
#include "numerics/shared_array/const_shared_array.hpp"
#include "numerics/operations/tensor.hpp"
#include "AFQMC/Hamiltonians/hdf5_helpers.hpp"
#include "AFQMC/HamiltonianOperations/detail/one_body.hpp"
#include "RealDenseHamiltonian.h"

namespace sfqmc
{
namespace afqmc
{

namespace
{

// cuTENSOR properties of the contractions with Cholesky tensors stored in single precision
nda::tensor::device::properties contraction_properties(MixedPrecision precision) {
  using namespace nda::tensor::device;
  compute_desc compute = compute_desc::F32;
  if(precision == MixedPrecision::tf32) {
    compute = compute_desc::TF32;
  } else if(precision == MixedPrecision::tf32x3) {
    compute = compute_desc::TF32X3;
  }
  return {.autotune = autotune_mode::INCREMENTAL, .incremental_count = utils::autotune_executions,
          .jit = jit_mode::DEFAULT, .compute = compute};
}

template<MEMORY_SPACE MEM, typename CholeskyReal> HamiltonianOperations<MEM>
build_operations(std::string const& fileName, int max_memory_MB, WALKER_TYPES type,
                 std::shared_ptr<utils::mpi_context_t<mpi3::communicator>> mpi,
                 nda::array<PsiT_Matrix<MEM>,2> const& PsiT,
                 nda::tensor::device::properties const& tensor_props)
{
  using CholeskyComplex = std::complex<CholeskyReal>;
  using nda::range;
  std::string base_error(" Error in RealDenseHamiltonian::getHamiltonianOperations():\n   ");
  auto all  = range::all;
  int nspin = ((type != COLLINEAR) ? 1 : 2);
  int npol  = ((type == NONCOLLINEAR) ? 2 : 1);
  int ndet = PsiT.extent(0);
  int nact_up = PsiT(0,0).extent(0);
  int NMO = PsiT(0,0).extent(1)/npol;
  int nspin_in_PsiT = PsiT.extent(1);
  int nspin_in_H1 = 1, npol_in_H1 = 1; // read/broadcast below
  int nspin_in_H2 = 1, npol_in_H2 = 1; // read/broadcast below
  utils::check(PsiT(0,0).extent(1)%npol==0, base_error + "Psi.size(1)%npol != 0");
  utils::check(nspin_in_PsiT == nspin, base_error + "nspin mismatch in PsiT {} != {} expected", nspin_in_PsiT, nspin);
  utils::check(nspin==1 or npol==1, base_error + "Both nspin and npol can not be >1 simultaneously."); 

  int nact_dn = (type == COLLINEAR ? PsiT(0,1).extent(0) : 0l);

  // number of cholesky vectors
  int ncv = 0;
  RealType E0;
  h5::file file;
  if (mpi->comm.root()) 
  {
    file = h5::file(fileName,'r');
    h5::group root = h5::group(file);
    h5::group g = root.open_group("Hamiltonian");

    E0 = read_energy_offset(root, "std", type, nact_up, nact_dn);

    {
      // hcore is always [nspin][npol][NMO][npol][NMO]. get_dataset_info reports the raw
      //   dataspace rank, which is one higher for an interleaved complex dataset;
      //   check_shape is what knows to tolerate that trailing dimension.
      auto l = h5::array_interface::get_dataset_info(g,"hcore");
      utils::check(l.rank() >= 2, base_error + "hcore has rank {}", l.rank());
      nspin_in_H1 = l.lengths[0];
      npol_in_H1  = l.lengths[1];
      utils::check_shape(l, "hcore", nspin_in_H1, npol_in_H1, NMO, npol_in_H1, NMO);
      utils::check(walkerDimsAreConvertible(nspin_in_H1, npol_in_H1, nspin, npol), "Hamiltonian with nspin: {}, npol: {} cannot be broadcasted to {}", nspin_in_H1, npol_in_H1, walkerTypeToString(type));
    }
    {
      // L is always [nspin][npol][NMO][npol][NMO][ncv], where nspin is either 1 (shared by
      //   every spin sector) or that of hcore. Spinor vectors (npol=2) are not supported.
      h5::group vgrp = g.open_group("DenseFactorized");
      auto l = h5::array_interface::get_dataset_info(vgrp,"L");
      utils::check(l.rank() >= 6, base_error + "DenseFactorized/L has rank {}", l.rank());
      nspin_in_H2 = l.lengths[0];
      ncv = l.lengths[5];
      utils::check(l.lengths[1] == 1, base_error + "spinor Cholesky vectors (npol: {}) are not supported", l.lengths[1]);
      utils::check(nspin_in_H2 == 1 || nspin_in_H2 == nspin_in_H1,
                   base_error + "DenseFactorized/L has nspin: {}, expected 1 or the nspin: {} of hcore", nspin_in_H2, nspin_in_H1);
      utils::check_shape(l, "DenseFactorized/L", nspin_in_H2, 1, NMO, 1, NMO, ncv);
    }
  }
  mpi->comm.broadcast_n(&ncv, 1, 0);
  mpi->comm.broadcast_n(&E0, 1, 0);
  mpi->comm.broadcast_n(&nspin_in_H1, 1, 0);
  mpi->comm.broadcast_n(&npol_in_H1, 1, 0);
  mpi->comm.broadcast_n(&nspin_in_H2, 1, 0);
  mpi->comm.broadcast_n(&npol_in_H2, 1, 0);

  // allocate shared arrays

  auto H1 = memory::share_from_root(*mpi, [&]() {
    h5::group g = h5::group(file).open_group("Hamiltonian"); 
    memory::array<HOST_MEMORY, ComplexType, 3> H1(nspin_in_H1, npol_in_H1 * NMO, npol_in_H1 * NMO);
    sfqmc::utils::h5_read(g,"hcore",nda::reshape(H1(), nspin_in_H1, npol_in_H1, NMO, npol_in_H1, NMO));
    return H1;
  });

  auto Likn = memory::share_from_root(*mpi, [&]() {
    h5::group g = h5::group(file).open_group("Hamiltonian");
    h5::group vgrp = g.open_group("DenseFactorized");
    if constexpr(std::is_same_v<CholeskyReal, RealType>) {
      auto Likn = memory::array<MEM,RealType,4>(nspin_in_H2*npol_in_H2,NMO,NMO,ncv);
      utils::h5_read(vgrp,"L",nda::reshape(Likn(), nspin_in_H2, 1, NMO, 1, NMO, ncv));
      return Likn;
    } else {
      // read and convert one (NMO, ncv) slab at a time, so the full tensor is never held in
      // double precision
      nda::array<CholeskyReal,4> Likn(nspin_in_H2*npol_in_H2,NMO,NMO,ncv);
      nda::array<RealType,2> slab(NMO,ncv);
      for(long isp = 0; isp < nspin_in_H2; ++isp) {
        for(long i = 0; i < NMO; ++i) {
          nda::h5_read(vgrp, "L", slab, std::tuple{isp, 0l, i, 0l, range::all, range::all});
          Likn(isp,i,all,all) = slab;
        }
      }
      return memory::to_memory_space<MEM>(std::move(Likn));
    }
  });

  mpi->comm.barrier();

  auto nel = std::to_array<long>({nact_up, (type == COLLINEAR ? nact_dn : 0l)});
  auto haj = half_rotate_hamiltonian<MEM>(*mpi, nel, nspin, npol, nspin_in_H1, npol_in_H1, NMO, PsiT(), H1());
  
  nda::array<memory::const_shared_array<MEM,CholeskyComplex,5>,1> Lnak(nspin);
  for(int is = 0; is < nspin; is++) {
    Lnak(is) = memory::share_from_ranks<MEM,CholeskyComplex,5,1>(*mpi,
        {ndet,npol,ncv,nel[is],NMO},
        [&,is](std::array<long,1> idx, auto&& block) {
      auto [id] = idx;
      if(nel[is] == 0) {
        return;  // empty sector (ndown==0): no rows to half-rotate
      }
      // PsiT in the precision of the Cholesky tensors
      auto PsiT_dense = math::sparse::to_array<'N'>(PsiT(id,is));
      memory::array<MEM,CholeskyComplex,2> Aai(PsiT_dense.shape());
      math::copy(PsiT_dense, Aai);
      auto Aai_r = memory::to_real_view(Aai);
      auto L_r = memory::to_real_view(block);
      for(int p=0; p<npol; ++p) {
        int ip_f = (is*npol + p) % (nspin_in_H2*npol_in_H2);

        auto Aai_is = Aai_r(all,nda::range(p*NMO,(p+1)*NMO),all);
        nda::tensor::contract(1.0,Aai_is,"aic",Likn()(ip_f,all,all,all),"ijn",
                              0.0,L_r(p,all,all,all,all),"najc");
      }
    });
  }

  // exchange potential, parallelize over (isp,i) to avoid temporary memory
  // v0(i,l) = -0.5 sum_j sum_n L[i][j][n] L[j][l][n] = -0.5 sum_j sum_n L[i][j][n] L[l][j][n]
  auto v0 = memory::share_from_ranks<HOST_MEMORY,RealType,3,2>(*mpi,
      {nspin_in_H2*npol_in_H2, NMO, NMO},
      [&](std::array<long,2> idx, auto&& block) {
    auto [isp, i] = idx;
    if constexpr (MEM==HOST_MEMORY && std::is_same_v<CholeskyReal, RealType>) {
      nda::tensor::contract(-0.5,Likn()(isp,i,all,all),"jn",
                                 Likn()(isp,all,all,all),"ljn",
                            0.0,block,"l");
    } else {
      // computed in the precision of the Cholesky tensors, the assignment converts to double
      memory::array<MEM,CholeskyReal,1> vt(NMO);
      nda::tensor::contract(-0.5,Likn()(isp,i,all,all),"jn",
                                 Likn()(isp,all,all,all),"ljn",
                            0.0,vt,"l");
      block = nda::to_host(vt);
    }
  });

  return HamiltonianOperations<MEM>(Real3IndexFactorization<MEM,CholeskyReal>(mpi,type,NMO,nact_up,nact_dn,
       std::move(H1), std::move(haj), std::move(Likn), std::move(Lnak), std::move(v0), E0,
       max_memory_MB, tensor_props));
}

} // namespace

template<MEMORY_SPACE MEM> HamiltonianOperations<MEM>
RealDenseHamiltonian::getHamiltonianOperations(WALKER_TYPES type,
                 std::shared_ptr<utils::mpi_context_t<mpi3::communicator>> mpi,
                 nda::array<PsiT_Matrix<MEM>,2> const& PsiT)
{
  if(mixed_precision == MixedPrecision::fp64) {
    return build_operations<MEM,RealType>(fileName, max_memory_MB, type, mpi, PsiT, {});
  }
  return build_operations<MEM,float>(fileName, max_memory_MB, type, mpi, PsiT,
                                     contraction_properties(mixed_precision));
}

// instantiate templates
template HamiltonianOperations<HOST_MEMORY> 
  RealDenseHamiltonian::getHamiltonianOperations<HOST_MEMORY>(WALKER_TYPES,
     std::shared_ptr<utils::mpi_context_t<mpi3::communicator>>,
     nda::array<PsiT_Matrix<HOST_MEMORY>,2>const&);
#if defined(ENABLE_DEVICE)
template HamiltonianOperations<DEVICE_MEMORY>
  RealDenseHamiltonian::getHamiltonianOperations<DEVICE_MEMORY>(WALKER_TYPES,
     std::shared_ptr<utils::mpi_context_t<mpi3::communicator>>,
     nda::array<PsiT_Matrix<DEVICE_MEMORY>,2>const&);
#endif

} // namespace afqmc
} // namespace sfqmc
