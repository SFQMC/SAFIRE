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


#include <array>
#include <cmath>
#include <format>
#include <functional>

#include "config.h"
#include "AFQMC/config.h"
#include "IO/app_loggers.h"
#include "utilities/check.hpp"
#include "AFQMC/Propagators/AFQMCBasePropagator.h"
#include "AFQMC/Propagators/construct_X.hpp"
#include "AFQMC/SlaterDeterminantOperations/orthogonalize.hpp"
#include "AFQMC/SlaterDeterminantOperations/propagate.hpp"
#include "AFQMC/Utilities/AFQMCTimer.h"
#include "AFQMC/Walkers/WalkerConfig.hpp"
#include "numerics/shared_array/const_shared_array.hpp"
#include "numerics/operations/exp.hpp"
#include "numerics/operations/tensor.hpp"

namespace sfqmc
{
namespace afqmc
{

namespace
{

// exp(-H1(s)/2) for each spin s of the hermitian H1, which only the root reads. P1 is real if H1 is,
// and dense or sparse as `dense` forces, or else whichever applies faster to walkers. Collective.
template<MEMORY_SPACE MEM>
OneBodyPropagator<MEM> generateP1(utils::mpi_context_t<mpi3::communicator>& mpi,
                                  nda::array<ComplexType,3> const& H1, std::optional<bool> dense,
                                  bool print_eigenvalues)
{
  auto all = nda::range::all;

  // a real H1 is exponentiated in real arithmetic, which leaves no roundoff in the imaginary part
  int real = 0;
  if(mpi.comm.root()) {
    real = nda::max_element(nda::abs(nda::imag(H1))) <= 1e-14 * nda::max_element(nda::abs(H1));
  }
  mpi.comm.broadcast_n(&real, 1, 0);

  auto build = [&]<typename T>(nda::array<T,3> const& X) -> OneBodyPropagator<MEM> {
    memory::const_shared_array<MEM,T,3> Pd = memory::share_from_root(mpi, [&] {
      nda::array<T,3> P(X.shape());
      for(int s = 0; s < X.extent(0); ++s) {
        P(s,all,all) = math::exp_hermitian(X(s,all,all), print_eigenvalues);
      }
      return memory::to_memory_space<MEM>(std::move(P));
    });
    if(dense.has_value() && *dense) {
      return Pd;
    }

    long nspin = Pd().extent(0);
    nda::array<PsiT_Matrix_t<T,MEM>,1> Ps(nspin);
    for(long s = 0; s < nspin; ++s) {
      Ps(s) = math::sparse::to_csr<MEM,int,int>(Pd()(s,all,all), 1e-8);
    }
    if(dense.has_value()) {
      return Ps;
    }

    // the root times both on a block of walker columns, and all ranks follow its choice
    int use_dense = 0;
    if(mpi.comm.root()) {
      constexpr long ncols = 128;
      long M = Pd().extent(1);
      memory::buffered_array<MEM,ComplexType,3> S(1, M, ncols);
      memory::buffered_array<MEM,ComplexType,3> PS(1, M, ncols);
      S() = 1.0;
      double t_dense = utils::function_timer<MEM>([&] { math::product(Pd()(0,all,all), S, PS); },
                                                  utils::autotune_executions);
      double t_sparse = utils::function_timer<MEM>([&] { math::product(Ps(0), S, PS); },
                                                   utils::autotune_executions);
      use_dense = t_dense < t_sparse;
      app_log(1, "  - {} 1-body propagator, applied to {} columns in {} s dense and {} s sparse; using {}",
              (real ? "Real" : "Complex"), ncols, t_dense, t_sparse, (use_dense ? "dense" : "sparse"));
    }
    mpi.comm.broadcast_n(&use_dense, 1, 0);
    if(use_dense) {
      return Pd;
    }
    return Ps;
  };

  if(real) {
    return build(nda::array<RealType,3>(-0.5 * nda::real(H1)));
  }
  return build(nda::array<ComplexType,3>(-0.5 * H1));
}

// The hermitian 1-body hamiltonian H1 = dt*(h + vn0 + sum_n vMF[n] vn) of wfn, one matrix per spin of
// its walker type, on the root, and an empty array elsewhere
template<MEMORY_SPACE MEM>
nda::array<ComplexType,3> generateH1(utils::mpi_context_t<mpi3::communicator>& mpi, Wavefunction<MEM>& wfn,
                                     double dt, memory::const_shared_array<MEM,ComplexType,1> const& vMF)
{
  app_log(1, "\n  - Generating a new 1-body propagator with timestep: {}", dt);
  nda::array<ComplexType,3> H1;
  if(!mpi.comm.root()) {
    return H1;
  }

  const int NMO = wfn.getNMO();
  const WALKER_TYPES walker_type = wfn.getWalkerType();
  int nspin = walker_type == COLLINEAR ? 2 : 1;
  int npol  = walker_type == NONCOLLINEAR ? 2 : 1;
  auto vMF_h = nda::to_host(vMF());
  H1 = wfn.getOneBodyPropagatorMatrix(dt, vMF_h);
  utils::check_shape(H1, "H1", nspin, npol*NMO, npol*NMO);

  memory::buffered_array<HOST_MEMORY, ComplexType, 3> H1tmp{H1};
  math::hermitize(H1);
  nda::tensor::add(1, H1, -1, H1tmp);
  if(nda::linalg::norm(nda::flatten(H1tmp())) > 1e-5) {
    app_warning("H1 is not hermitian!");
  }
  return H1;
}

// The mean-field potential vMF that the propagator subtracts from the fields; zero unless `subtract`.
// Also updates the potentials of the discrete propagators of wfn for the timestep dt. Collective.
template<MEMORY_SPACE MEM>
memory::const_shared_array<MEM,ComplexType,1> generate_vMF(utils::mpi_context_t<mpi3::communicator>& mpi,
                                                          Wavefunction<MEM>& wfn, double dt, bool subtract,
                                                          bool natural_shift)
{
  const int NMO = wfn.getNMO();
  const WALKER_TYPES walker_type = wfn.getWalkerType();
  const long nCV = wfn.number_of_cholesky_vectors();
  const nda::array<int,1> field_types = wfn.getFieldTypes();
  bool discrete_propg = false;
  for(long n = 0; n < field_types.size(); ++n) {
    if(is_discrete(PropagatorTypes(field_types(n)))) {
      discrete_propg = true;
      break;
    }
  }

  // discrete propagators set up their own vMF from the mean-field densities <n_i>
  memory::buffered_array<MEM,ComplexType,1> vMF_discrete(nCV);
  if(discrete_propg) {
    int npol = walker_type == NONCOLLINEAR ? 2 : 1;
    nda::array<ComplexType,1> nMF(2*NMO, ComplexType(0.0));
    auto Gmf_shm = wfn.G_MF();
    if(mpi.comm.root()) {
      auto Gmf = nda::to_host(Gmf_shm());
      for(int i = 0; i < npol*NMO; i++) {
        nMF(i) = Gmf(0,i,i);
      }
      if(walker_type == COLLINEAR) {
        for(int i = 0; i < NMO; i++) {
          nMF(i+NMO) = Gmf(1,i,i);
        }
      }
    }
    mpi.broadcast(nMF);
    wfn.update_potentials(dt, nMF, vMF_discrete, natural_shift);
  }

  memory::buffered_array<MEM,ComplexType,1> vt(nCV);
  vt() = 0.0;
  if(subtract) {
    // collective
    wfn.vMF(vt, dt);
    if(wfn.getHamType() == HamiltonianType::model_hamiltonian) {
      // depending on charge/spin, you should also set imag/real parts to zero
      if(discrete_propg) {
        for(long n = 0; n < field_types.size(); ++n) {
          if(is_discrete(PropagatorTypes(field_types(n)))) {
            vt(nda::range(n,n+1)) = vMF_discrete(nda::range(n,n+1));
          }
        }
      }
    } else {
      // continuous propagator, charge decomposition: vt is real
      math::zero_imag(vt);
    }
  }
  return memory::share_from_root(mpi, [&] { return memory::array<MEM,ComplexType,1>(vt()); });
}

} // namespace

template<MEMORY_SPACE MEM>
AFQMCBasePropagator<MEM>::AFQMCBasePropagator(const PropagatorParameters& params,
                                              std::shared_ptr<utils::mpi_context_t<mpi3::communicator>> mpi_,
                                              Wavefunction<MEM>& wfn_,
                                              std::shared_ptr<utils::RandomGenerator_t<MEM>> r,
                                              double dt)
    : mpi(mpi_),
      wfn(std::addressof(wfn_)),
      rng(r),
      FieldTypes(wfn->getFieldTypes()),
#if defined(ENABLE_DEVICE)
      FieldTypes_dev(FieldTypes()),
#endif
      rng_block_size(wfn->number_of_cholesky_vectors()),
      timestep(dt)
{
  app_log(1, section(std::format("Initializing Propagator \"{}\"", params.name)));

  utils::check(bool(mpi), "Error: Null mpi_context.");
  auto [nspins_in_vHS, npol_in_vHS] = wfn->vHS_dims();
  app_log(1,"vHS dimensions: nspins = {}, npol = {}", nspins_in_vHS, npol_in_vHS);
  auto hamtype(wfn->getHamType());
  vbias_bound        = resolved(params.vbias_bound, "vbias_bound");
  upper_cutoff_scale = resolved(params.upper_cutoff_scale, "upper_cutoff_scale");
  lower_cutoff_scale = resolved(params.lower_cutoff_scale, "lower_cutoff_scale");
  denseP2            = resolved(params.denseP2, "denseP2");

  order               = params.taylor_n;
  weight_bound_floor    = params.weight_bound_floor;
  weight_bound_fraction = params.weight_bound_fraction;
  subtractMF         = params.subtractMF;
  hybrid              = params.hybrid;
  printP1eV           = params.printP1eigval;
  if(not mpi->comm.root()) printP1eV = false;
  free_projection     = params.free_projection;
  denseP1             = params.denseP1;
  debug_verbosity     = params.debug_verbosity;
  natural_shift       = params.natural_shift;
  use_cp_constraint   = params.use_cp_constraint;
  project_force_bias      = params.project_force_bias;

  utils::check(!free_projection || hybrid, "BasePropagator: free_projection requires hybrid = true.");
  utils::check(weight_bound_floor > 0.0, "weight_bound_floor must be positive, got {}",
               weight_bound_floor);
  utils::check(weight_bound_fraction > 0.0 && weight_bound_fraction <= 1.0,
               "weight_bound_fraction must be in (0,1], got {}", weight_bound_fraction);

  utils::check(denseP2 or hamtype == HamiltonianType::model_hamiltonian, "denseP2=false only allowed with ModelHamiltonian.");

  app_log(1,"energy offset (E0): {}", wfn->energy_offset());
  app_log(1,"cutoff scales (upper/lower): {} / {}", upper_cutoff_scale, lower_cutoff_scale);
  app_log(1,"weight bound: max({}, {} * target population) per walker",
          weight_bound_floor, weight_bound_fraction);
  if(denseP2)
    app_log(1,"Using dense 2-body propagator (vHS)");
  else
    app_log(1,"Using sparse 2-body propagator (vHS)");

  if(nspins_in_vHS>1)
    app_log(1, "Using a spin-dependent vHS.");
  if(npol_in_vHS>1)
    app_log(1, "Using a polarization-dependent vHS.");

  if (hybrid)
    app_log(1,"Using hybrid method to calculate the weights during the propagation.");
  else
    app_log(1,"Using local energy method to calculate the weights during the propagation.");
  if(natural_shift)
    app_log(1, "Using natural shifts with discrete propagators.");

  if (debug_verbosity) {
    app_warning("Using debug verbosity. THIS WILL GENERATE A LOT OF OUTPUT. Intended for debugging purposes with a few walkers only.");
  }

  // read orbital matrix if excited state propagator
  excitedState = false;
  // Excited-state propagator is disabled pending re-implementation (it was an
  // abort-only stub).
  /*
  if (excited_file != "" && i_ >= 0 && a_ >= 0)
  {
    if (i_ < NMO && a_ < NMO)
    {
      if (i_ >= nup || a_ < nup)
        utils::check(false," Errors: Inconsistent excited orbitals for alpha electrons. ");
      excitedState        = true;
      maxOccupExtendedMat = {a_, ndown};
      numExcitations      = {1, 0};
      excitations.push_back({i_, a_});
    }
    else if (i_ >= NMO && a_ >= NMO)
    {
      if (i_ >= NMO + ndown || a_ < NMO + ndown)
        utils::check(false," Errors: Inconsistent excited orbitals for beta electrons. ");
      excitedState        = true;
      maxOccupExtendedMat = {nup, a_ - NMO};
      numExcitations      = {0, 1};
      excitations.push_back({i_ - NMO, a_ - NMO});
    }
    else
    {
      utils::check(false," Errors: Inconsistent excited orbitals. ");
    }
    utils::check(false," Error: Finish implementation. ");
    // read from hdf5
    //readWfn(excited_file, excitedOrbMat_, NMO, maxOccupExtendedMat.first, maxOccupExtendedMat.second);
  }
  */

  vMF = generate_vMF<MEM>(*mpi, *wfn, timestep, subtractMF, natural_shift);
  if(mpi->comm.root()) {
    auto vMF_h = nda::to_host(vMF());
    RealType vmax = 0;
    for(long n = 0; n < vMF_h.size(); ++n) {
      vmax = std::max(vmax, std::abs(vMF_h(n)));
    }
    app_log(1, "Largest component of Mean-field subtraction potential: {}", vmax);
    if(vmax > vbias_bound) {
      app_warning("WARNING: Mean-field subtraction potential has components outside vbias_bound.");
      app_warning("         Consider increasing vbias_bound. max(vMF[n])={}, vbias_bound={}", vmax, vbias_bound);
    }
  }
  P1 = generateP1<MEM>(*mpi, generateH1(*mpi, *wfn, timestep, vMF), denseP1, printP1eV);
}

template<MEMORY_SPACE MEM>
template<char TA, typename VHS_t>
void AFQMCBasePropagator<MEM>::apply_propagators(WalkerSet<MEM>& wset, VHS_t const& v, bool P1inv)
{
  auto const [nspin, npol] = walkerTypeToDims(wset.getWalkerType());
  // v may have a single spin component for both spins
  std::visit([&](auto const& P) {
    for(int s = 0; s < nspin; ++s) {
      auto const spin = s == 0 ? Alpha : Beta;
      auto SM         = wset.isFiniteTemperature() ? wset.UMatrices(spin) : wset.SlaterMatrices(spin);
      det_ops::Propagate<TA>(npol, SM, P()(s, nda::ellipsis{}), v(s % v.extent(0), nda::ellipsis{}), order);
    }
  }, P1inv ? *P1_inv : P1);
}

template<MEMORY_SPACE MEM>
template<char TA, typename VHS_t>
void AFQMCBasePropagator<MEM>::apply_propagators(WALKER_TYPES wtype, memory::array_view<MEM, ComplexType, 4> X,
                                                 VHS_t const& v, bool P1inv)
{
  auto const all           = nda::range::all;
  auto const [nspin, npol] = walkerTypeToDims(wtype);
  std::visit([&](auto const& P) {
    for(int s = 0; s < nspin; ++s) {
      det_ops::Propagate<TA>(npol, X(all, s, all, all), P()(s, nda::ellipsis{}), v(s % v.extent(0), nda::ellipsis{}),
                             order);
    }
  }, P1inv ? *P1_inv : P1);
}

/*
 * Propagates the walker population nsteps forward.
 */
template<MEMORY_SPACE MEM>
void AFQMCBasePropagator<MEM>::Propagate(WalkerSet<MEM>& wset, RealType Eshift, int nt)
{
  auto setup_timer = timers.setup.start();
  const RealType dt = timestep;
  int nwalk        = wset.size();
  int nCV     = wfn->number_of_cholesky_vectors();
  bool ft = wset.isFiniteTemperature();

  memory::buffered_array<MEM,ComplexType,1> meanfield_factor(nwalk);
  memory::buffered_array<MEM,ComplexType,1> hybrid_weight(nwalk, 0.0);
  memory::buffered_array<MEM,ComplexType,1> new_overlaps(nwalk, 0.0);
  memory::buffered_array<MEM,ComplexType,2> new_energies(nwalk, 3);
  new_energies() = ComplexType(0.0);

  setup_timer.stop();

  // store current time-slice for finite-T walkers
  if (ft)
    wset.setTauStep(nt);

  memory::buffered_array<MEM,ComplexType,2> X(nwalk, nCV);
  // 1. Calculate vbias for initial configuration
  if(free_projection) {
    X() = ComplexType(0.0);
  } else {
    if(!ft) {
      wfn->vbias(wset, X, dt);
    } else {
      wfn->vbias(wset, X, dt, nt-1);
    }
  }

  // 2. Assemble X(nwalk, nCV)
  auto assemble_X_time = timers.assemble_X.start();
  assemble_X(X, hybrid_weight);
  // The mean-field subtraction splits 0.5*sum_n v_n^2 into 0.5*sum_n (v_n - vMF_n)^2 (applied by
  // vHS) plus sum_n vMF_n*v_n (folded into the 1-body propagator) minus the c-number
  // 0.5*sum_n vMF_n^2, which nothing else applies. Folding it in here puts that constant back into
  // the reconstructed local energy. Only its real part is kept: the imaginary part is a global
  // phase, so it cancels in every estimator ratio, but it must not reach the constraint angle,
  // where a constant offset inside max(0,cos(theta)) would bias the projection.
  //
  // meanfield_factor[iw] = im * sum_m X[iw,m]*vMF[m] - 0.5*Re(sum_m vMF[m]^2);
  // W_MSsub = exp(-meanfield_factor), careful with sign convention
  ComplexType im(0.0,1.0);
  meanfield_factor() = -0.5 * nda::blas::dot(vMF(), vMF()).real();
  nda::blas::gemv(im, X(), vMF(), 1.0, meanfield_factor());
  assemble_X_time.stop();

  //std::cout<<" X: " <<nda::sum(nda::to_host(X)) <<std::endl;

  // Store X in wset if back propagating
  if(wset.NumBackProp() > 0) {
    wset.storeFields(wset.getHistoryPos() % wset.NumBackProp(), X);
  }

  if(denseP2) {
    // 3. Calculate vHS
    auto vHS_time = timers.vHS.start();
    auto vHS = wfn->vHS(X, dt);
    vHS_time.stop();

    // 4. Propagate walkers
    auto propagate_time = timers.propagate.start();
    apply_propagators<'N'>(wset,vHS);
    propagate_time.stop();
  } else {
    // 3. Calculate vHS
    auto vHS_time = timers.vHS.start();
    auto vHS = wfn->vHS_sparse(X, dt);
    vHS_time.stop();

    // 4. Propagate walkers
    auto propagate_time = timers.propagate.start();
    apply_propagators<'N'>(wset,vHS);
    propagate_time.stop();
  }

  // 5. Calculate local energy/overlap
  auto pseudo_energy_time = timers.pseudo_energy.start();
  if (hybrid)
    wfn->Log_Overlap(wset, new_overlaps);
  else
    wfn->Energy(wset, new_energies, new_overlaps);
  pseudo_energy_time.stop();


  // 6. update weights/energy/etc, apply constrains/bounds/etc
  auto extra_time = timers.extra.start();

  growth_sums = GrowthSums{};
  walker_update(wset, hybrid, free_projection, use_cp_constraint, dt, Eshift,
                wfn->energy_offset(), new_overlaps, new_energies, meanfield_factor, hybrid_weight,
                lower_cutoff_scale, upper_cutoff_scale, debug_verbosity, eloc_bound_stats,
                growth_sums);

  // 7. bound the weights, so that no single walker can dominate the population before the
  //    next branching
  bound_walker_weights(wset, weight_bound_floor, weight_bound_fraction, weight_bound_stats);

  if(wset.NumBackProp() > 0) {
    wset.advanceHistoryPos();
  }
  extra_time.stop();
}

template<MEMORY_SPACE MEM>
RealType AFQMCBasePropagator<MEM>::growthEnergy() const
{
  std::array<ComplexType, 2> sums{growth_sums.weighted_factor, growth_sums.weight};
  mpi->comm.all_reduce_in_place_n(sums.data(), sums.size(), std::plus<>());
  return growth_sums.Eshift - std::log(std::abs((sums[0] / sums[1]).real())) / timestep;
}

/*
 * This routine assumes that the 1 body propagator does not need updating
 * Input:
 *  - nbsteps: # of back propagation steps to perform.
 *  - nStabalize: # of steps between ortogonalization
 *  - wset: walker set, contains field history
 *  - Refs(nwalk, number_of_references, npol*NMO, nel)
 *  - logdetR(nwalk, number_of_references)
 */
template<MEMORY_SPACE MEM>
void AFQMCBasePropagator<MEM>::BackPropagate(int nbpsteps, int nStabalize, WalkerSet<MEM>& wset,
        memory::array_view<MEM,ComplexType,4> Refs, memory::array_view<MEM,ComplexType,2> logdetR)
{
  using nda::range;
  auto all = range::all;
  auto walker_type = wset.getWalkerType();
  int npol         = (walker_type == NONCOLLINEAR) ? 2 : 1;
  int nspin        = (walker_type == COLLINEAR) ? 2 : 1;
  int nwalk        = wset.size();
  int nCV          = wfn->number_of_cholesky_vectors();
  int nrefs        = Refs.extent(1);
  // Dimensions inferred from the walker Slater matrices (nwalk, npol*NMO, naea/naeb).
  const int NMO    = int(wset.SlaterMatrices(Alpha).extent(1)) / npol;
  const int nup    = int(wset.SlaterMatrices(Alpha).extent(2));
  const int ndown  = (walker_type == COLLINEAR) ? int(wset.SlaterMatrices(Beta).extent(2)) : 0;
  int nel          = ( walker_type==COLLINEAR ? nup+ndown : nup );

  utils::check(Refs.shape() == std::array<long,4>{nwalk,nrefs,npol*NMO,nel},
               "Size mismatch");
  utils::check(logdetR.shape() == std::array<long,2>{nwalk,nrefs}, "Size mismatch");

  // Fields(nwalk, steps, nCV)
  auto Fields = wset.getFields();
  utils::check(nbpsteps > 0, "Error in BackPropagate: nbpsteps:{}",nbpsteps);
  utils::check(Fields.extent(1) >= nbpsteps, "Size mismatch");
  utils::check(Fields.extent(0) == nwalk and Fields.extent(2) == nCV, "Size mismatch");

  memory::buffered_array<MEM,ComplexType,3> SMA(nwalk, npol*NMO, nup);
  memory::buffered_array<MEM,ComplexType,3> SMB(nwalk, npol*NMO,
                                                (walker_type==COLLINEAR ? ndown : 0));
  memory::buffered_array<MEM,ComplexType,2> X(nwalk, nCV);
  memory::buffered_array<MEM,ComplexType,1> ldet(nwalk);
  logdetR() = ComplexType(0.0);

  // 0. copy SlaterMatrix to SMA/SMB
  if(nup > 0) {
    SMA() = wset.SlaterMatrices(Alpha);
  }
  if(walker_type==COLLINEAR && ndown > 0) {
    SMB() = wset.SlaterMatrices(Beta);
  }

  int nfields = wset.NumBackProp();
  int slot    = wset.getHistoryPos() % nfields;
  for (int ni = nbpsteps - 1; ni >= 0; --ni)
  {
    // walk the field ring backwards from the newest entry; the cursor is already
    // advanced for the next step, so step back before reading
    slot = ((slot == 0) ? nfields - 1 : slot - 1);
    // 1. Get X(nwalk,nCV) from wset
    X() = Fields(all,slot,all);

    if(denseP2) {

      // 2. Calculate vHS
      auto vHS = wfn->vHS(X, timestep);

      // MAM: can do all references together in principle,
      //      would consume more memory but be very efficient in GPU!
      for (int nr = 0; nr < nrefs; ++nr)
      {
        // 3. copy reference to SlaterMatrix
        if(nup > 0) {
          math::copy(Refs(all,nr,all,range(nup)), wset.SlaterMatrices(Alpha));
        }
        if(walker_type==COLLINEAR && ndown > 0) {
          math::copy(Refs(all,nr,all,range(nup,nup+ndown)), wset.SlaterMatrices(Beta));
        }

        // 4. Propagate walkers
        apply_propagators<'H'>(wset,vHS);

        // always end (n==0) with an orthogonalization
        if (ni == 0 || ni % nStabalize == 0) {
          ldet() = ComplexType(0.0);
          det_ops::orthogonalize(wset, ldet);
          nda::tensor::add(ComplexType(1.0),ldet,"w",ComplexType(1.0),logdetR(all,nr),"w");
        }

        // 5. copy reference to back
        if(nup > 0) {
          math::copy(wset.SlaterMatrices(Alpha), Refs(all,nr,all,range(nup)));
        }
        if(walker_type==COLLINEAR && ndown > 0)
          math::copy(wset.SlaterMatrices(Beta), Refs(all,nr,all,range(nup,nup+ndown)));
      }

    } else {

      // 2. Calculate vHS
      auto vHS = wfn->vHS_sparse(X, timestep);
      utils::check(vHS.extent(0) == nspin, "Size mismatch");
      utils::check((vHS(0).shape()==std::array<long,2>{nwalk*npol*NMO,nwalk*npol*NMO}) and
               (vHS(nspin-1).shape() == std::array<long,2>{nwalk*npol*NMO,nwalk*npol*NMO}),
               "Size mismatch");

      for (int nr = 0; nr < nrefs; ++nr)
      {
        // 3. copy reference to SlaterMatrix
        math::copy(Refs(all,nr,all,range(nup)),wset.SlaterMatrices(Alpha));
        if(walker_type==COLLINEAR)
          math::copy(Refs(all,nr,all,range(nup,nup+ndown)),wset.SlaterMatrices(Beta));

        // 4. Propagate walkers
        apply_propagators<'H'>(wset,vHS);

        // always end (n==0) with an orthogonalization
        if (ni == 0 || ni % nStabalize == 0) {
          ldet() = ComplexType(0.0);
          det_ops::orthogonalize(wset, ldet);
          nda::tensor::add(ComplexType(1.0),ldet,"w",ComplexType(1.0),logdetR(all,nr),"w");
        }

        // 5. copy reference to back
        math::copy(wset.SlaterMatrices(Alpha), Refs(all,nr,all,range(nup)));
        if(walker_type==COLLINEAR)
          math::copy(wset.SlaterMatrices(Beta), Refs(all,nr,all,range(nup,nup+ndown)));
      }

    }
  }

  // 6. restore the Slater Matrix
  wset.SlaterMatrices(Alpha) = SMA();
  if(walker_type==COLLINEAR)
    wset.SlaterMatrices(Beta) = SMB();

  mpi->comm.barrier();
}

/*
 * Propagate "operator states" forward in time using stored fields.
 */
template<MEMORY_SPACE MEM>
void AFQMCBasePropagator<MEM>::PropagateOperators(int nsteps, WalkerSet<MEM>& wset,
        memory::array_view<MEM,ComplexType,4> X, memory::array_view<MEM,ComplexType,4> Y,
        memory::array_view<MEM,ComplexType,4> M)
{
  using nda::range;
  auto all = range::all;
  auto walker_type = wset.getWalkerType();
  int npol         = (walker_type == NONCOLLINEAR) ? 2 : 1;
  int nspin        = (walker_type == COLLINEAR) ? 2 : 1;
  int nwalk        = wset.size();
  int nCV          = wfn->number_of_cholesky_vectors();
  ComplexType one(1.0,0.0);
  // Dimensions inferred from the walker Slater matrices (nwalk, npol*NMO, naea/naeb).
  const int NMO    = int(wset.SlaterMatrices(Alpha).extent(1)) / npol;
  const int nup    = int(wset.SlaterMatrices(Alpha).extent(2));
  const int ndown  = (walker_type == COLLINEAR) ? int(wset.SlaterMatrices(Beta).extent(2)) : 0;

  // Fields(nwalk, steps, nCV)
  auto Fields = wset.getFields();
  utils::check(Fields.extent(1) >= nsteps, "Size mismatch");
  utils::check(Fields.extent(0) == nwalk and Fields.extent(2) == nCV, "Size mismatch");
  utils::check(nsteps > 0, "Error in PropagateOperators: nsteps:{}",nsteps);

  if(!P1_inv) {
    P1_inv = generateP1<MEM>(*mpi, -generateH1(*mpi, *wfn, timestep, vMF), denseP1, printP1eV);
  }

  {
    memory::buffered_array<MEM,ComplexType,2> Xfield(nwalk, nCV);
    // MAM: Regularization is done after all nsteps are applied.
    //      If this leads to instabilities (e.g. for large nsteps),
    //      apply regularization inside this loop with some frequency
    // replay the nsteps most recent slots of the ring, oldest first
    int nfields = wset.NumBackProp();
    int slot    = (wset.getHistoryPos() % nfields + nfields - nsteps) % nfields;
    for (int i = 0; i < nsteps; ++i, slot = (slot + 1) % nfields)
    {

      // 1. Get Xfield(nwalk,nCV) from wset
      Xfield() = Fields(all,slot,all);

      if(denseP2) {

        // 2. Calculate vHS
        auto vHS = wfn->vHS(Xfield, timestep);

        // 4. Propagate walkers
        apply_propagators<'N'>(walker_type, X, vHS);
        // scale vHS by -1, since we need ma::H( B^(-1) )
        nda::tensor::scale(ComplexType(-1.0),vHS);
        apply_propagators<'H'>(walker_type, Y, vHS, true);
      } else {

        // 2. Calculate vHS
        auto vHS = wfn->vHS_sparse(Xfield, timestep);
        utils::check(vHS.extent(0) == nspin, "Size mismatch");
        utils::check((vHS(0).shape()==std::array<long,2>{nwalk*npol*NMO,nwalk*npol*NMO}) and
                 (vHS(nspin-1).shape() == std::array<long,2>{nwalk*npol*NMO,nwalk*npol*NMO}),
                 "Size mismatch");

        // 4. Propagate walkers
        apply_propagators<'N'>(walker_type, X, vHS);
        // scale vHS by -1, since we need ma::H( B^(-1) )
        nda::tensor::scale(ComplexType(-1.0),vHS(0).values());
        if(nspin==2)
          nda::tensor::scale(ComplexType(-1.0),vHS(1).values());
        apply_propagators<'H'>(walker_type, Y, vHS, true);

      }

    }

  }

  // 4.Regularize states using the current walker's Slater Matrix (which should be orthonormal)
  // Ynew = S * H(S) * Y
  // M += H(Ynew) * X
  // Xnew = X - S * H(S) * X
  // where S is the walker's Slater Matrix.
  SpinTypes stype[2] = {Alpha, Beta};
  int nel[2] = {nup, ndown};

  if constexpr (MEM==HOST_MEMORY) {

    for(int ispin=0; ispin<nspin; ispin++) {

      auto SM = wset.SlaterMatrices(stype[ispin]);
      memory::buffered_array<MEM,ComplexType,2> SY(nel[ispin], npol*NMO);

      for(int iw=0; iw<nwalk; ++iw) {

        auto SM_iw  = SM(iw,all,all);
        auto X_iw  = X(iw,ispin,all,all);
        auto Y_iw  = Y(iw,ispin,all,all);
        auto M_iw  = M(iw,ispin,all,all);

        // SY = H(S) * Y
        nda::blas::gemm(nda::dagger(SM_iw),Y_iw,SY);

        // Ynew = S * SY
        nda::blas::gemm(SM_iw,SY,Y_iw);

        // M += H(Ynew) * X
        nda::blas::gemm(one,nda::dagger(Y_iw),X_iw,one,M_iw);

        // SY = H(S) * X
        nda::blas::gemm(nda::dagger(SM_iw),X_iw,SY);

        // Xnew = X - S * SY
        nda::blas::gemm(-one,SM_iw,SY,one,X_iw);

      } // iw

    } // ispin

  } else {

    for(int ispin=0; ispin<nspin; ispin++) {

      memory::buffered_array<MEM,ComplexType,3> SY(nwalk, nel[ispin], npol*NMO);

      // SY = H(S) * Y
      nda::tensor::contract(nda::conj(wset.SlaterMatrices(stype[ispin])), "nki",
                       Y(all,ispin,all,all), "nkj", SY, "nij");

      // Ynew = S * SY
      nda::tensor::contract(wset.SlaterMatrices(stype[ispin]), "nik",
                       SY, "nkj", Y(all,ispin,all,all), "nij");

      // M += H(Ynew) * X
      nda::tensor::contract(one, nda::conj(Y(all,ispin,all,all)), "nki",
                                 X(all,ispin,all,all), "nkj",
                            one, M(all,ispin, all, all), "nij");

      // SY = H(S) * X
      nda::tensor::contract(nda::conj(wset.SlaterMatrices(stype[ispin])), "nki",
                       X(all,ispin,all,all), "nkj", SY, "nij");

      // Xnew = X - S * SY
      nda::tensor::contract(-one, wset.SlaterMatrices(stype[ispin]), "nik", SY, "nkj",
                            one, X(all,ispin,all, all), "nij");

    } // ispin

  } // MEM
  mpi->comm.barrier();
}

template<MEMORY_SPACE MEM>
void AFQMCBasePropagator<MEM>::assemble_X(memory::array_view<MEM,ComplexType,2> X,
                                          memory::array_view<MEM,ComplexType,1> HWs,
                                          bool addRAND)
{
  // On entry, X(iw,m) = vbias(iw,m);
  // remember to call vbi = apply_bound_vbias(*vb);

  auto [nwalk,nCV] = X.shape();

  // Count force-bias (vbias) clamp hits for the end-of-run report. On entry X(iw,m) still holds
  // the raw vbias, so re-evaluate the exact magnitude condition construct_X uses to clamp it.
  // Host-only (X is on device for DEVICE_MEMORY); device counting is not supported.
  if constexpr (MEM == HOST_MEMORY) {
    auto Xv = X();
    for (long iw = 0; iw < nwalk; ++iw)
      for (long m = 0; m < nCV; ++m) {
        ++vbias_bound_stats.total;
        if (std::abs(Xv(iw, m)) > vbias_bound) ++vbias_bound_stats.upper;
      }
  }
  // generate random numbers
  utils::check( rng_block_size >= nCV, "Error in assemble_X: rng_block_size < nCV.");
  memory::buffered_array<MEM,RealType,2> RNGbuff(nwalk,rng_block_size);
  RNGbuff() = RealType(0.0);
  if (addRAND)
  {
    // always generate rng_block_size per walker, to keep generators synchronized in
    // correlated sampling calculations
    rng->sampleUniformFields(nda::flatten(RNGbuff));
  }


  HWs() = 0.0;

  if constexpr (MEM==DEVICE_MEMORY) {
#if defined(ENABLE_DEVICE)
    construct_X(use_cp_constraint or project_force_bias, free_projection, vbias_bound, FieldTypes_dev, vMF, HWs, RNGbuff, X);
#endif
  } else {
    detail::construct_X_impl f{use_cp_constraint || project_force_bias, free_projection, vbias_bound, FieldTypes, vMF(), HWs(), RNGbuff(), X()};
    for(long iw = 0; iw < nwalk; ++iw) {
      for(long m = 0; m < nCV; ++m) {
        f(iw, m);
      }
    }
  }
}

template<MEMORY_SPACE MEM>
void AFQMCBasePropagator<MEM>::Orthogonalize(WalkerSet<MEM>& wset)
{
  memory::buffered_array<MEM,ComplexType,1> ldet(wset.size(),0.0);
  det_ops::orthogonalize(wset,ldet);
  wfn->Log_Overlap(wset);
}

template class AFQMCBasePropagator<HOST_MEMORY>;

#if defined(ENABLE_DEVICE)
template class AFQMCBasePropagator<DEVICE_MEMORY>;
#endif

} // namespace afqmc


} // namespace sfqmc
