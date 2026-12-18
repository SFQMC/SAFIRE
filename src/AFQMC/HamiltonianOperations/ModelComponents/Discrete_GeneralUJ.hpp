/*
 * This file is distributed under the Apache License, Version 2.0 License.
 * See LICENSE file in top directory for details.
 *
 * Copyright (c) 2021-2025 The Simons Foundation, Inc.
 *
 * You may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *      http://www.apache.org/licenses/LICENSE-2.0
 *
 */

#pragma once

#include <vector>
#include <type_traits>

#include "config.h"
#include "AFQMC/config.h"
#include "utilities/check.hpp"
#include "utilities/check_shape.hpp"
#include "utilities/mpi_context.h"

#include "numerics/operations/bisect.hpp"
#include "numerics/sparse/sparse.hpp"
#include "numerics/shared_array/const_shared_array.hpp"

namespace sfqmc
{
namespace afqmc
{

template<MEMORY_SPACE MEM, bool REAL>
class Discrete_GeneralUJ
{
  using ValueType     = typename std::conditional_t<REAL, RealType, ComplexType>;

  template<class T>
  using csrMat = math::sparse::csr_matrix<T, MEM, int, int>;

public:
  Discrete_GeneralUJ(std::shared_ptr<utils::mpi_context_t<mpi3::communicator>> _mpi,
                     WALKER_TYPES type,
                     PropagatorTypes ptype,  
                     memory::const_shared_array<MEM,ComplexType,1>&& h0_,
                     math::sparse::CSRMatrix auto&& vn_,
                     math::sparse::CSRMatrix auto&& vnT_,
                     math::sparse::CSRMatrix auto&& u1_,
                     math::sparse::CSRMatrix auto&& u2_,
                     bool shift_ = false,
                     [[maybe_unused]] bool p_shift_ = false
                    )
      : mpi(_mpi),
        walker_type(type),
        propg_type(ptype),
        nCV(0),
        shift_one_body_terms(shift_),
        h0(std::move(h0_)),
        U1(std::move(u1_)),
        U2(std::move(u2_)),
        SpVn(std::move(vn_)),
        SpVnT(std::move(vnT_))
  {
    utils::check(is_discrete(propg_type), "Error: Wrong PropagatorTypes argument in Discrete_GeneralUJ.");
    nCV = SpVn.extent(1);
    utils::check(SpVn.extent(0) == SpVnT.extent(1), "Size mismatch");
    utils::check(SpVn.extent(1) == SpVnT.extent(0), "Size mismatch");
    utils::check(SpVn.extent(0) == h0.extent(0), "");
  }

  /*
   * n2IJ maps an index in the ordering of the sparse structures to the ordering 
   * of H1 (the generic spin ordering of 1-body operators)
   */
  void addOneBodyPropagatorMatrix(nda::array<ComplexType,3> & H1, double dt,
                                  [[maybe_unused]] nda::array<ComplexType, 1> const& vMF,
                                  nda::array<long,1> const& n2IJ)
  {

    utils::check(initialized, " Error: Using uninitialized Discrete_GeneralUJ object. Call update first."); 
    int npol  = walker_type == NONCOLLINEAR ? 2 : 1;
    int nspin = walker_type == COLLINEAR ? 2 : 1;
    int NMO = H1.extent(1) / npol;

    utils::check(H1.shape() == std::array<long,3>{nspin, npol*NMO, npol*NMO}, "Shape mismatch");
    utils::check(n2IJ.extent(0) == h0.extent(0), "Size mismatch");
    utils::check(n2IJ.extent(0) == hMF.extent(0), "Size mismatch");

    // if shift_one_body_terms is false, both h0 and hMF are included in vHS
    if(shift_one_body_terms) { 
      auto H1d = nda::flatten(H1);
      auto h0_h = nda::to_host(h0());
      nda::copy_select(true, n2IJ, ComplexType(dt), h0_h, ComplexType(1.0), H1d);
      auto hMF_h = nda::to_host(hMF());
      nda::copy_select(true, n2IJ, ComplexType(dt), hMF_h, ComplexType(1.0), H1d);
    }  
  }

  void getFieldTypes(nda::MemoryVector auto && v) const {
    utils::check(v.size() == nCV, "Size mismatch");
    v() = int(propg_type);
  }

  template<class map_t>
  void update(double dt, nda::MemoryVector auto&& nI, nda::MemoryVector auto&& n2IJ, 
              map_t& IJ2n, nda::MemoryVector auto&& vMF, bool natural_shift)
  {
    // store dt and check?
    initialized = true; 
    setup_Vn_hmf(dt,nI,n2IJ,IJ2n,vMF,natural_shift);
  }

  // v(w,IJ) = sum_n Vn(IJ,n) X(w,n)
  void vHS(nda::MemoryArrayOfRank<2> auto const& X, nda::MemoryMatrix auto& v, double dt)
  {
    auto all = nda::range::all;
    utils::check(initialized," Error: Using uninitialized Discrete_GeneralUJ object. Call update first."); 
    utils::check(X.extent(0) == v.extent(0), "Size mismatch");
    utils::check(SpVn.extent(1) == X.extent(1), "Size mismatch");
    utils::check(SpVn.extent(0) == v.extent(1), "Size mismatch");
    utils::check(v.extent(1) == h0.extent(0), "Size mismatch");
    utils::check(v.extent(1) == hMF.extent(0), "Size mismatch");

    math::sparse::csrmm<'N'>(ComplexType(1.0), SpVn, nda::transpose(X), 
                             ComplexType(1.0), nda::transpose(v));

    if(shift_one_body_terms) return;
  
    // multiply by '-i' to compensate for factor of 'i' implicit in the propagator
    ComplexType ia(0.0, dt);

    // v(w,n) = v(w,n) + ia*h0(n);
    if constexpr (MEM==HOST_MEMORY){
      for(int iw=0; iw<v.extent(0); ++iw) v(iw,all) += ia*(h0()+hMF());     
    }
    else {
      //nda::tensor::add(ia,h0(),"i",ComplexType(1.0),v,"wi");
      //nda::tensor::add(ia,hMF(),"i",ComplexType(1.0),v,"wi");
      //FIX: need a better solution here
      for(int iw=0; iw<v.extent(0); ++iw){
        nda::tensor::add(ia,h0(),"i",ComplexType(1.0),v(iw,all),"i");
        nda::tensor::add(ia,hMF(),"i",ComplexType(1.0),v(iw,all),"i");
      }
    }
  }

  // v(w,n) = sum_IJ VnT(n,IJ) G(w,IJ)
  void vbias(nda::MemoryArrayOfRank<2> auto const& G, nda::MemoryArrayOfRank<2> auto&& v, double dt)
  {
    utils::check(initialized," Error: Using uninitialized Discrete_GeneralUJ object. Call update first."); 
    utils::check(SpVnT.extent(0) == v.extent(1), "Size mismatch");
    utils::check(SpVnT.extent(1) == G.extent(1), "Size mismatch");
    utils::check(G.extent(0) == v.extent(0), "Size mismatch");

    math::sparse::csrmm<'N'>(ComplexType(1.0), SpVnT, nda::transpose(G), 
                             ComplexType(1.0), nda::transpose(v));
  }

  int number_of_ke_vectors() const { return nCV; }
  int number_of_cholesky_vectors() const { return nCV; }

private:

  std::shared_ptr<utils::mpi_context_t<mpi3::communicator>> mpi;

  WALKER_TYPES walker_type;

  PropagatorTypes propg_type;

  // this class unfortunately doesn't quite satisfy RAII, 
  // since it needs a timestep and on-site MF occupancies to setup properly.
  bool initialized = false;

  int nCV;
  // if shift_one_body_terms=true, h0 is added to the one body propagator.
  // otherwise it is added through vHS
  bool shift_one_body_terms = false;

  // All sparse matrices have a compact representation of IJ, as defined
  // by n2IJ in ModelHamOps. 

  // constant one-body term associated with the 
  // interacting term.
  memory::const_shared_array<MEM,ComplexType,1> h0;

  // 1-body part of MF subtraction. Not given by vMF in discrete case!!!
  // Empty until update() runs; rebuilt wholesale on every update.
  memory::const_shared_array<MEM,ComplexType,1> hMF;

  // the opposite-spin U1 and same-spin U2 interactions (see ModelInteractionKind), kept on the host
  math::sparse::csr_matrix<ValueType,HOST_MEMORY,int,int> U1;
  math::sparse::csr_matrix<ValueType,HOST_MEMORY,int,int> U2;

  // HS operator 
  csrMat<ComplexType> SpVn;

  // transposed HS operator 
  csrMat<ComplexType> SpVnT;

  // HS operator and 1-body MF subtraction terms depend on timestep
  // and on MF onsite occupations.    
  // follows build_model_terms from Hamiltonians/ModelHamOpsGenerator.h,
  // but uses correct prefactors, which are now functions of dt*U and nMFJ = <nI +- nJ>   
  // assumes nMF[i] = <c^{+}_i c_i>_MF is the mean-field site occupations. UHF convention for
  // spin ordering (e.g. all up, followed by all down).   
  // assuming onsite densities are real...
  // This is a collective call!
  template<class map_t>     
  void setup_Vn_hmf(double dt, nda::MemoryVector auto const& nMF, 
                    nda::MemoryVector auto const& n2IJ, map_t& IJ2n, 
                    nda::MemoryVector auto&& vMF, bool natural_shift)
  {
    // if dt == 0, it will mess up the sparsity structure below
    utils::check(dt > 0, "dt has to be positive");
    
    int NMO = U1.extent(0);

// you also want a way to guarantee also in the cpu that the term already exists, 
// not being dynamically added. Add another version of += that works on gpus and that
// aborts if the term doesn't already exists...

    utils::check_shape(nMF, "nMF", 2 * NMO);

    int nIJ = n2IJ.extent(0);
    RealType sign = is_charge(propg_type) ? 1.0 : -1.0;
    int M = NMO;	
    int M2 = walker_type == NONCOLLINEAR ? 2*M : M;

    nda::array<ComplexType,1> hMF_h(nIJ, ComplexType(0.0));

    if(mpi->comm.root()) {

      math::sparse::csr_matrix<ComplexType, HOST_MEMORY, int, int> VnT({SpVnT.extent(0),SpVnT.extent(1)},4);
      // save parameters to avoid excessive recalculation
      std::vector<std::tuple<RealType,RealType,ComplexType,ComplexType>> params; 

      // the position of the density n_a of spin-orbital a in n2IJ
      auto density = [&](long a) { return IJ2n[a * M2 + a % M2]; };
      // the field alpha (n_a + sign n_b) of Uij n_a n_b, with mean-field occupation nMF[a] + sign nMF[b]
      int nFields = 0;
      auto add_field = [&](ValueType Uij, long a, long b) {
        auto [alpha, n_ab, nMF_ab] = get_parameters(dt, Uij, nMF[a] + sign * nMF[b], natural_shift, params);
        auto na = density(a);
        auto nb = density(b);
        vMF[nFields] = alpha * nMF_ab;
        hMF_h[na] += sign * Uij * n_ab;
        hMF_h[nb] += Uij * n_ab;
        VnT[nFields][na] += alpha;
        VnT[nFields++][nb] += sign * alpha;
      };

      // the fields in the order of build_model_terms, which put into U1 and U2 only entries it made fields of
      for(long i = 0; i < M; ++i) {
        for(long p = U1.row_begin(i); p < U1.row_end(i); ++p) {
          long j = U1.columns(p);
          add_field(U1.values(p), i, j + M);
          if(i != j) {
            add_field(U1.values(p), i + M, j);
          }
        }
      }
      for(long i = 0; i < M; ++i) {
        for(long p = U2.row_begin(i); p < U2.row_end(i); ++p) {
          long j = U2.columns(p);
          add_field(U2.values(p), i, j);
          add_field(U2.values(p), i + M, j + M);
        }
      }

      VnT.remove_empty_spaces();
      // sparse matrices should be compatible
      // if for some reason they are not, you need to communicate entire csr_matrix
      {
        utils::check(VnT.nnz() == SpVnT.nnz(), "Error: Contact developers."); 
        nda::range rng(VnT.nnz());
        auto col_h = nda::to_host(SpVnT.columns());
        utils::check(nda::sum(nda::abs(VnT.columns()(rng)-col_h(rng)))==0, "Error: Contact developers."); 
        SpVnT.values() = VnT.values();
      }
      {
        // now transpose  
        nda::array<ComplexType,2> Vn_array = math::sparse::to_array<'T'>(VnT);
        auto Vn = math::sparse::to_csr<HOST_MEMORY,int,int>(Vn_array);
        utils::check(Vn.nnz() == SpVn.nnz(), "Error: Contact developers.");
        nda::range rng(Vn.nnz());
        auto col_h = nda::to_host(SpVn.columns());
        utils::check(nda::sum(nda::abs(Vn.columns()(rng)-col_h(rng)))==0, "Error: Contact developers.");
        SpVn.values() = Vn.values();
      }

    } // mpi->comm.root()

    mpi->broadcast(vMF);
    mpi->broadcast(SpVn.values());
    mpi->broadcast(SpVnT.values());
    hMF = memory::share_from_root(*mpi, [&] { return memory::to_memory_space<MEM>(std::move(hMF_h)); });
  }

  // The coupling alpha of the discrete field of U n_a n_b, over O = n_a + sign n_b, and the shift n of its one-body
  // counterterm, for the mean-field occupation nMF_ of O. O takes the values c - 1, c and c + 1, with c = 1 for
  // charge and c = 0 for spin. ½ Σ_x e^{iαx(O - nMF)} = cos(α (O - nMF)) is e^{-dt U n_a n_b} up to a one-body term
  // and a constant if, with μ = |nMF - c|,
  //   cos(α (1 + μ)) cos(α (1 - μ)) / cos²(α μ) = e^{-sign dt U}.
  // That has closed forms for μ = 0 and μ = 1, and is bisected between them otherwise. alpha is real for sign U > 0
  // and imaginary for sign U < 0. tol bounds the parts that have to vanish, and how close μ has to be to 0 or 1.
  // not sure if these equations hold for complex U (actual non-zero complex part...)
  template<typename T>
  std::tuple<ComplexType, ComplexType, ComplexType>
  get_parameters(double dt, ValueType U_, T nMF_, bool natural_shift,
                 std::vector<std::tuple<RealType, RealType, ComplexType, ComplexType>>& params, double tol = 1e-8) {
    constexpr double bisect_tol      = 1e-12;
    constexpr int    bisect_max_iter = 300;
    utils::check(std::abs(U_) > tol, "Error in Discrete_GeneralUJ::get_parameters: U==0.");
    utils::check(std::abs(std::imag(U_)) < tol, "Error in Discrete_GeneralUJ::get_parameters: imag(U) > 0 not yet allowed.");
    utils::check(std::abs(std::imag(nMF_)) < tol, "Error in Discrete_GeneralUJ::get_parameters: imag(nMF) > 0. Should not happen.");

    RealType const sign = is_charge(propg_type) ? 1.0 : -1.0;
    RealType const center = is_charge(propg_type) ? 1.0 : 0.0;
    RealType const nMF = natural_shift ? center : std::real(nMF_);
    RealType const nu = nMF - center;
    RealType const mu = std::abs(nu);
    utils::check(mu <= 1.0 + tol, "Error in Discrete_GeneralUJ::get_parameters: nMF = {} is out of range.", nMF);
    // just keep real part for now... Not sure what to do otherwise
    RealType const Ud = std::real(U_);
    for(auto const& [U_known, nMF_known, alpha_known, n_known] : params) {
      if(std::abs(Ud - U_known) < 1e-4 && std::abs(nMF - nMF_known) < 1e-4) {
        return {alpha_known, n_known, nMF};
      }
    }

    // the closed forms, cos α = e^{-sign dt U / 2} for μ = 0 and cos² α = 1 / (2 - e^{-sign dt U}) for μ = 1. acos
    // takes the complex branch for arguments above 1: acos(x) = -i acosh(x).
    double const target = std::exp(-sign * dt * Ud);
    ComplexType const alpha0 = std::acos(ComplexType(std::exp(-sign * dt * 0.5 * Ud)));
    ComplexType const alpha1 = std::acos(std::sqrt(ComplexType(1.0 / (2.0 - target))));
    ComplexType alpha;
    if(mu < tol) {
      alpha = alpha0;
    } else if(std::abs(mu - 1.0) < tol) {
      alpha = alpha1;
    } else {
      // bisection over |alpha| along the ray of the closed forms, the real or the imaginary axis
      ComplexType const dir = alpha0 / std::abs(alpha0);
      utils::check(std::abs(std::imag(alpha1 / dir)) <= tol,
                   "Error in Discrete_GeneralUJ::get_parameters: Unexpected value. Report problem.");
      auto f = [&](double a) {
        ComplexType const c = std::cos(a * mu * dir);
        return target - std::real(std::cos(a * (1.0 + mu) * dir) * std::cos(a * (1.0 - mu) * dir) / (c * c));
      };
      double const x0 = std::abs(alpha0);
      double const x1 = std::abs(alpha1);
      auto root = math::bisect(f, std::min(x0, x1), std::max(x0, x1), bisect_tol, bisect_max_iter);
      utils::check(root.converged, "Error in Discrete_GeneralUJ::get_parameters: Problems bracketing root.");
      alpha = root.lower * dir;
    }
    utils::check(std::abs(std::cos(alpha * (1.0 - nu))) > tol,
                 "Error in Discrete_GeneralUJ::get_parameters: cos(alpha*(1-nu)) == 0.");
    ComplexType const n =
        center - sign * (std::log(std::cos(alpha * (1.0 + nu)) / std::cos(alpha * (1.0 - nu))) / (2.0 * dt * Ud));
    app_log(1, " Discrete Propagator parameter: dt={}, U={}, nMF={}, alpha={}, n={}", dt, Ud, nMF, alpha, n);
    params.emplace_back(Ud, nMF, alpha, n);
    return {alpha, n, nMF};
  }
};

} // namespace afqmc

} // namespace sfqmc

