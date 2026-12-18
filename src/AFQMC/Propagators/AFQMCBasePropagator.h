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

#pragma once

#include <cmath>
#include <optional>
#include <variant>
#include <vector>

#include "IO/app_loggers.h"
#include "IO/banner.hpp"
#include "AFQMC/parameters.hpp"
#include "utilities/Random.hpp"
#include "utilities/check.hpp"

#include "AFQMC/config.h"

#include "numerics/shared_array/const_shared_array.hpp"
#include "AFQMC/Walkers/WalkerSet.hpp"
#include "AFQMC/Wavefunctions/Wavefunction.hpp"
#include "AFQMC/Propagators/WalkerSetUpdate.hpp"

namespace sfqmc
{
namespace afqmc
{

// The 1-body propagator, one matrix per spin, dense or sparse, real or complex
template<MEMORY_SPACE MEM>
using OneBodyPropagator = std::variant<memory::const_shared_array<MEM, ComplexType, 3>,
                                       memory::const_shared_array<MEM, RealType, 3>,
                                       nda::array<PsiT_Matrix_t<ComplexType, MEM>, 1>,
                                       nda::array<PsiT_Matrix_t<RealType, MEM>, 1>>;

template<MEMORY_SPACE MEM>
class AFQMCBasePropagator
{

public:
  AFQMCBasePropagator() = delete;

  AFQMCBasePropagator(const PropagatorParameters& params,
                      std::shared_ptr<utils::mpi_context_t<mpi3::communicator>> mpi_,
                      Wavefunction<MEM>& wfn_,
                      std::shared_ptr<utils::RandomGenerator_t<MEM>> r,
                      double dt);

  void Propagate(WalkerSet<MEM>& wset, RealType Eshift, int nt = 0);

  void BackPropagate(int nbpsteps, int nStabalize, WalkerSet<MEM>& wset,
                     memory::array_view<MEM,ComplexType,4> Refs,
                     memory::array_view<MEM,ComplexType,2> logdetR);

  void PropagateOperators(int steps, WalkerSet<MEM>& wset,
                          memory::array_view<MEM,ComplexType,4> X,
                          memory::array_view<MEM,ComplexType,4> Y,
                          memory::array_view<MEM,ComplexType,4> M);

  /// Whether Propagate leaves the components of the local energy on the walkers. Only the
  /// local energy update evaluates them; hybrid propagation does not.
  bool stores_local_energy() const { return !hybrid; }

  int number_of_cholesky_vectors() const { return wfn->number_of_cholesky_vectors(); }

  /// Growth estimator of the energy over the last propagation step (see GrowthSums). Propagate keeps
  /// only this rank's sums, so that a step does not synchronize the ranks; this call reduces them and is
  /// collective.
  RealType growthEnergy() const;

  void Orthogonalize(WalkerSet<MEM>& wset);

  void set_rng_block_size(int sz) { rng_block_size = sz; }

  // Report, at the end of the calculation, how often the propagation bounding boxes were
  // triggered: the force-bias (vbias) clamp and the local-energy (eloc) clamp. Counters are
  // aggregated across all ranks; only the root prints. `Eshift` is the value the caller ends
  // the run with, which fixes the eloc clamp window reported here.
  void printBoundStatistics(RealType Eshift) {
    long buf[9] = {vbias_bound_stats.total,  vbias_bound_stats.upper,  vbias_bound_stats.lower,
                   eloc_bound_stats.total,   eloc_bound_stats.upper,   eloc_bound_stats.lower,
                   weight_bound_stats.total, weight_bound_stats.upper, weight_bound_stats.lower};
    mpi->comm.all_reduce_in_place_n(&buf[0], 9, std::plus<>());
    if (not mpi->comm.root()) return;
    long vb_tot = buf[0], vb_up = buf[1];
    long el_tot = buf[3], el_up = buf[4], el_lo = buf[5];
    long wb_tot = buf[6], wb_up = buf[7];
    auto pct = [](long h, long t) { return t > 0 ? 100.0 * double(h) / double(t) : 0.0; };

    app_log(1, "\n{}", banner("Bounding-box trigger statistics"));

    app_log(1, " Force-bias clamp  [|vbias| > vbias_bound], per (walker,field):");
    if (vb_tot == 0)
      app_log(1, "   not measured (host-side counting only).");
    else
      app_log(1, "   operations: {}   hits: {} ({:.4f}%)  [upper/magnitude: {} ({:.4f}%)]",
              vb_tot, vb_up, pct(vb_up, vb_tot), vb_up, pct(vb_up, vb_tot));

    app_log(1, " Local-energy clamp  [outside Eshift ± (upper|lower)_cutoff_scale*sqrt(2/dt)], per walker:");
    app_log(1, "   final Eshift: {}, clamp window: [{}, {}]", Eshift,
            Eshift - lower_cutoff_scale * std::sqrt(2.0 / timestep),
            Eshift + upper_cutoff_scale * std::sqrt(2.0 / timestep));
    if (el_tot == 0)
      app_log(1, "   not triggered (0 operations counted).");
    else
      app_log(1, "   operations: {}   hits: {} ({:.4f}%)  [upper: {} ({:.4f}%), lower: {} ({:.4f}%)]",
              el_tot, el_up + el_lo, pct(el_up + el_lo, el_tot),
              el_up, pct(el_up, el_tot), el_lo, pct(el_lo, el_tot));

    app_log(1, " Walker-weight clamp  [|w| > max({}, {}*target population)], per walker:",
            weight_bound_floor, weight_bound_fraction);
    if (wb_tot == 0)
      app_log(1, "   not triggered (0 operations counted).");
    else
      app_log(1, "   operations: {}   hits: {} ({:.4f}%)", wb_tot, wb_up, pct(wb_up, wb_tot));
    app_log(1, "{}\n", hrule());
  }


private:
  // mpi_context
  std::shared_ptr<utils::mpi_context_t<mpi3::communicator>> mpi;

  Wavefunction<MEM>* wfn = nullptr;

  // forces a dense or sparse 1-body propagator; unset, the faster one is used
  std::optional<bool> denseP1;
  // vHS in sparse and dense forms
  // Only ModelHamiltonian has sparse vHS
  bool denseP2 = true;
  // P1(ispin) = exp(-H1(ispin)/2)
  OneBodyPropagator<MEM> P1;
  // exp(+H1/2), to propagate operator orbitals; built on first use
  std::optional<OneBodyPropagator<MEM>> P1_inv;

  memory::const_shared_array<MEM, ComplexType, 1> vMF;

  std::shared_ptr<utils::RandomGenerator_t<MEM>> rng;

// erase
//utils::RandomGenerator_t<> rng_h = utils::RandomGenerator_t<>(777);

  nda::array<int,1> FieldTypes;
#if defined(ENABLE_DEVICE)
  memory::array<MEM,int,1> FieldTypes_dev;
#endif

  // number of random numbers to generate for each walker at each step.
  // In general, rng_block_size will be set to the number of cholesky vectors.
  // In correlated sampling calculations, this will be the maximum number of cholesky
  // vectors in all systems, which is needed to keep the generators synchronized. 
  int rng_block_size = 0;

  RealType timestep;
  int order = 6;
  bool printP1eV = false;

  RealType vbias_bound;
  bool subtractMF = true;

  // type of propagation
  bool free_projection = false;
  bool hybrid = true;
  double upper_cutoff_scale = 10.0;
  double lower_cutoff_scale = 1.0;
  double weight_bound_floor = 100.0;
  double weight_bound_fraction = 0.1;
  bool natural_shift = true;
  bool use_cp_constraint = false;
  bool project_force_bias = false;

  bool debug_verbosity = false;

  // Diagnostic counters: how often the propagation bounding boxes are triggered over the run.
  BoundStats vbias_bound_stats;  // force-bias (vbias) clamp, counted per (walker,field)
  BoundStats eloc_bound_stats;   // local-energy (eloc) clamp, counted per walker
  BoundStats weight_bound_stats; // walker-weight clamp, counted per walker

  // this rank's growth estimator sums of the last Propagate call
  GrowthSums growth_sums;

  // excited state propagator
  bool excitedState = false;
  std::vector<std::pair<int, int>> excitations;
  memory::const_shared_array<MEM, ComplexType, 3> excitedOrbMat;
  std::pair<int, int> maxOccupExtendedMat;
  std::pair<int, int> numExcitations;

  void assemble_X(memory::array_view<MEM,ComplexType,2> X,
                  memory::array_view<MEM,ComplexType,1> HWs,
                  bool addRAND = true);

  // Definitions live in AFQMCBasePropagator.cpp, next to their only callers.
  template<char TA, typename VHS_t>
  void apply_propagators(WalkerSet<MEM>& wset, VHS_t const& v, bool P1inv = false);

  // X[nwalk][nspin][npol*NMO][npol*NMO]
  template<char TA, typename VHS_t>
  void apply_propagators(WALKER_TYPES wtype, memory::array_view<MEM, ComplexType, 4> X, VHS_t const& v,
                         bool P1inv = false);

};

} // namespace afqmc

} // namespace sfqmc

