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
////////////////////////////////////////////////////////////////////////////////

#pragma once

#include <memory>
#include <vector>

#include "AFQMC/config.h"
#include "AFQMC/Estimators/Estimators.hpp"
#include "AFQMC/parameters.hpp"
#include "AFQMC/Propagators/Propagator.hpp"
#include "AFQMC/Walkers/WalkerSet.hpp"
#include "AFQMC/Wavefunctions/Wavefunction.hpp"
#include "utilities/mpi_context.h"
#include "utilities/Random.hpp"

namespace sfqmc::afqmc {

/// Correlated sampling version of run_afqmc (S. Chen, Y. Yang, M. A. Morales and S. Zhang, Phys. Rev. Research 5,
/// 043169 (2023)): the stage's own system (system 0: walker_set, wavefunction, propagator, estimators, set up by
/// execute_simulation) is projected together with the further systems of stage.correlated_sampling, each with its own
/// hamiltonian and wavefunction. All systems write to `<output_name>.results.h5`, system m to the stage group
/// `Stage<stage_index>_cs<m>`; execute_simulation has named the estimators of system 0 accordingly.
///
/// System m >= 1 starts as after a reset (reset_correlated_systems) and propagates with a copy of field_rng, so that
/// all systems draw identical auxiliary-field random numbers (the same number per walker and step). Step by step,
/// every system takes the same steps as run_afqmc, and the population control is correlated_population_control: one
/// comb on a reference weight, every walker of every system keeping its ratio to that weight. Eshift is relaxed per
/// system during equilibration. With reset_interval > 0, the systems m >= 1 restart from the walkers of system 0
/// every reset_interval steps after equilibration. Instantiated for host memory only.
template<MEMORY_SPACE MEM>
void run_afqmc_correlated(std::shared_ptr<utils::mpi_context_t<boost::mpi3::communicator>> mpi,
                          AFQMCParameters const& params,
                          ExecuteParameters const& stage,
                          int stage_index,
                          RealType Eshift,
                          WalkerSet<MEM>& walker_set,
                          Wavefunction<MEM>& wavefunction,
                          Propagator<MEM>& propagator,
                          Estimators<MEM>& estimators,
                          WavefunctionLookup<MEM> const& wavefunction_for,
                          std::shared_ptr<utils::RandomGenerator_t<MEM>> const& field_rng);

/// Dynamic reset (Chen et al., Fig. 4): every system m >= 1 takes over the walkers of system 0, reweighted to its own
/// trial wavefunction, w_m = w_0 |<T_m|phi>/<T_0|phi>|, with the overlaps and local energies of wavefunctions[m]; the
/// hybrid pseudo energy restarts from that local energy. Instantiated for host memory only.
template<MEMORY_SPACE MEM>
void reset_correlated_systems(std::vector<WalkerSet<MEM>*> const& wsets,
                              std::vector<Wavefunction<MEM>*> const& wavefunctions);

} // namespace sfqmc::afqmc
