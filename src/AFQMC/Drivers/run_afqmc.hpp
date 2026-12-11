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

#include <string>
#include <vector>

#include "AFQMC/config.h"
#include "AFQMC/Estimators/Estimators.hpp"
#include "AFQMC/parameters.hpp"
#include "AFQMC/Propagators/Propagator.hpp"
#include "AFQMC/Walkers/WalkerSet.hpp"
#include "AFQMC/Wavefunctions/Wavefunction.hpp"
#include "utilities/mpi_context.h"

namespace sfqmc::afqmc {

/// Projects the walker population of every system for `exec.steps` steps and writes the measurements to
/// `<output_name>.results.h5`. wsets[m], propagators[m], estimators[m], wavefunctions[m] and Eshift[m] belong to
/// system m.
///
/// The estimators are offered every step and each one measures at an interval of its own, in
/// steps. Nothing is measured during the first `exec.equilibration_steps` steps; `Eshift` is
/// damped towards the growth energy once per step instead, and stops moving once the
/// measurements begin.
///
/// Without `exec.correlated_sampling` there is a single system, the stage's own. With it, the further systems are
/// projected together with system 0 (S. Chen, Y. Yang, M. A. Morales and S. Zhang, Phys. Rev. Research 5, 043169
/// (2023)): every system draws identical auxiliary-field random numbers from a generator of its own, seeded alike, the
/// population control is correlated_population_control (one comb on a reference weight, every walker of every
/// system keeping its ratio to that weight), Eshift is relaxed per system, and with reset_interval > 0 the systems
/// m >= 1 restart from the walkers of system 0 every reset_interval steps after equilibration. System m writes to
/// the stage group `Stage<N>_cs<m>`.
template<MEMORY_SPACE MEM>
void run_afqmc(utils::mpi_context_t<boost::mpi3::communicator>& mpi,
               std::string const& output_name,
               ExecuteParameters const& exec,
               std::vector<RealType> Eshift,
               std::vector<WalkerSet<MEM>>& wsets,
               std::vector<Propagator<MEM>>& propagators,
               std::vector<Estimators<MEM>>& estimators,
               std::vector<Wavefunction<MEM>*> const& wavefunctions);

/// Dynamic reset (Chen et al., Fig. 4): every system m >= 1 takes over the walkers of system 0, reweighted to its own
/// trial wavefunction, w_m = w_0 |<T_m|phi>/<T_0|phi>|, with the overlaps and local energies of wavefunctions[m]; the
/// hybrid pseudo energy restarts from that local energy.
template<MEMORY_SPACE MEM>
void reset_correlated_systems(std::vector<WalkerSet<MEM>>& wsets, std::vector<Wavefunction<MEM>*> const& wavefunctions);

/// Correlation metric of correlated sampling (Chen et al., Eq. 9) on the normalized weights x_{n,m} = |w_{n,m}|/a_m,
/// with a_m the average weight of system m over the global population of N walkers:
/// Q = (1/N) sum_n sqrt(M sum_m x_{n,m}^2 / (sum_m x_{n,m})^2 - 1); 0 when all systems carry the same weights.
/// Collective over mpi.comm.
template<MEMORY_SPACE MEM>
RealType correlation_metric(utils::mpi_context_t<boost::mpi3::communicator>& mpi,
                            std::vector<WalkerSet<MEM>> const& wsets);

} // namespace sfqmc::afqmc
