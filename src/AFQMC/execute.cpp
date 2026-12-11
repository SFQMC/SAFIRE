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

#include <algorithm>
#include <filesystem>
#include <format>
#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "AFQMC/config.h"
#include "AFQMC/Drivers/run_afqmc.hpp"
#include "AFQMC/Drivers/run_ftafqmc.hpp"
#include "AFQMC/Drivers/average_energy.hpp"
#include "AFQMC/Estimators/Estimators.hpp"
#include "AFQMC/execute.hpp"
#include "AFQMC/Hamiltonians/Hamiltonian.hpp"
#include "AFQMC/parameter_defaults.hpp"
#include "AFQMC/Propagators/AFQMCBasePropagator.h"
#include "AFQMC/Propagators/Propagator.hpp"
#include "AFQMC/Utilities/AFQMCTimer.h"
#include "AFQMC/Walkers/WalkerSet.hpp"
#include "AFQMC/Wavefunctions/Wavefunction.hpp"
#include "IO/app_loggers.h"
#include "IO/banner.hpp"
#include "utilities/check.hpp"
#include "utilities/FairDivide.hpp"
#include "utilities/Random.hpp"

namespace sfqmc::afqmc {

namespace {

// assumes wfn.Energy(Wset) has been called
// Then prints the energy breakdown
template<typename WlkSet>
void print_initial_energy(WlkSet& wset) {
  app_log(1, "Local Energy of starting determinant ");
  app_log(1, "  - Total energy    : {:f}", wset[0].energy());
  app_log(1, "  - One-body energy : {:f}", wset[0].get_property(E1_));
  app_log(1, "  - Coulomb energy  : {:f}", wset[0].get_property(EJ_));
  app_log(1, "  - Exchange energy : {:f}", wset[0].get_property(EXX_));
}

/// The wavefunction named `wavefunction_name` with the hamiltonian `hamiltonian_name`, built on first use and cached
/// afterwards, so that a later stage, an estimator or a correlated system naming the same pair shares this one. A
/// wavefunction keeps the integrals it needs from its hamiltonian, so one used with two hamiltonians is built twice.
///
/// The hamiltonian is only needed to build a wavefunction, so it is built here and released again
/// as soon as the wavefunction has taken what it needs from it.
template<MEMORY_SPACE MEM>
Wavefunction<MEM>& construct_wavefunction(std::shared_ptr<utils::mpi_context_t<boost::mpi3::communicator>> mpi,
                                          std::map<std::pair<std::string, std::string>, Wavefunction<MEM>>& wavefunctions,
                                          AFQMCParameters const& params,
                                          std::string const& wavefunction_name,
                                          std::string const& hamiltonian_name,
                                          WALKER_TYPES walker_type,
                                          bool finiteT,
                                          int nwalkers) {
  auto const key = std::pair{wavefunction_name, hamiltonian_name};
  auto entry     = wavefunctions.find(key);
  if(entry == wavefunctions.end()) {
    Hamiltonian hamiltonian =
        Hamiltonian::from_params(mpi, find_block(params.hamiltonians, hamiltonian_name, "hamiltonian"));

    entry = wavefunctions
                .emplace(key,
                         Wavefunction<MEM>::from_params(
                             mpi, find_block(params.wavefunctions, wavefunction_name, "wavefunction"),
                             walker_type, finiteT, hamiltonian, nwalkers))
                .first;
  }

  // a cached wavefunction was built for the walker type of the stage that first asked for it, and
  // cannot be reinterpreted as another one
  utils::check(entry->second.getWalkerType() == walker_type,
               "The wavefunction \"{}\" was built for {} walkers, but is now used with {} ones.",
               wavefunction_name, walkerTypeToString(entry->second.getWalkerType()),
               walkerTypeToString(walker_type));

  return entry->second;
}

/// Appends systems 1..M-1 of a correlated sampling stage to the stage's systems, which hold its own system 0
/// (S. Chen, Y. Yang, M. A. Morales and S. Zhang, Phys. Rev. Research 5, 043169 (2023)). System m gets a copy of
/// system 0's walker set, a propagator drawing from a field generator of its own with system 0's seed field_seed
/// (identical auxiliary-field random numbers in every system), and estimators writing to Stage<stage_index>_cs<m>.
/// It starts as after a reset (reset_correlated_systems), with its own initial Eshift. `propagators` must have room
/// for all systems, because the estimators keep references to their propagators.
template<MEMORY_SPACE MEM>
void add_correlated_systems(std::shared_ptr<utils::mpi_context_t<boost::mpi3::communicator>> mpi,
                            AFQMCParameters const& params,
                            ExecuteParameters const& stage,
                            int stage_index,
                            WavefunctionLookup<MEM> const& wavefunction_for,
                            utils::SeedType field_seed,
                            std::vector<RealType>& Eshifts,
                            std::vector<WalkerSet<MEM>>& wsets,
                            std::vector<Propagator<MEM>>& propagators,
                            std::vector<Estimators<MEM>>& estimators,
                            std::vector<Wavefunction<MEM>*>& wavefunctions) {
  auto const& systems                = stage.correlated_sampling->systems;
  int const M                        = int(systems.size()) + 1;
  std::string const& propagator_name = block_name(stage.propagator, "propagator");
  int max_ncv                        = wavefunctions[0]->number_of_cholesky_vectors();

  for(int m = 1; m < M; ++m) {
    std::string const& ham_name = block_name(systems[m - 1].hamiltonian, "hamiltonian");
    std::string const& wfn_name = block_name(systems[m - 1].wavefunction, "wavefunction");
    app_log(1, section(std::format("Correlated system {}: hamiltonian \"{}\", wavefunction \"{}\"", m, ham_name,
                                   wfn_name)));
    Wavefunction<MEM>& wfn_m = wavefunction_for(wfn_name, ham_name);
    max_ncv                  = std::max(max_ncv, wfn_m.number_of_cholesky_vectors());

    WalkerSet<MEM>& wset_m = wsets.emplace_back(wsets[0]);
    wfn_m.runtime_optimization(wset_m);

    Propagator<MEM>& prop_m = propagators.emplace_back(AFQMCBasePropagator<MEM>(
        find_block(params.propagators, propagator_name, "propagator"), mpi, wfn_m,
        std::make_shared<utils::RandomGenerator_t<MEM>>(field_seed), resolved(stage.timestep, "timestep")));

    // the estimators take what they need from the stage parameters on construction
    ExecuteParameters stage_m = stage;
    if(stage_m.estimators.energy) {
      stage_m.estimators.energy->wavefunction = wfn_name;
      stage_m.estimators.energy->hamiltonian  = ham_name;
    }
    estimators.emplace_back(mpi, std::format("Stage{}_cs{}", stage_index, m), stage_m, wset_m, wfn_m, prop_m,
                            wavefunction_for);
    wavefunctions.push_back(&wfn_m);
  }

  // every system m >= 1 starts as after a reset: system 0's walkers, reweighted to its own trial wavefunction,
  // with its own local energies
  reset_correlated_systems(wsets, wavefunctions);
  for(int m = 1; m < M; ++m) {
    Eshifts.push_back(stage.initial_Eshift ? *stage.initial_Eshift : averageEnergy<MEM>(*mpi, wsets[m]));
  }

  // every propagator draws the same number of random numbers per walker and step
  for(auto& prop : propagators) {
    prop.set_rng_block_size(max_ncv);
  }
}

} // namespace

template<MEMORY_SPACE MEM>
void execute_simulation(std::shared_ptr<utils::mpi_context_t<boost::mpi3::communicator>> mpi,
                        AFQMCParameters const& params) {
  // every execute block appends its own stage to one results file, so a stale file from a
  // previous run has to go before the first stage writes
  if(mpi->comm.root()) {
    std::filesystem::remove(std::format("{}.results.h5", params.output_name));
  }
  mpi->comm.barrier();

  bool const finiteT = params.driver == DriverType::ftafqmc;

  std::map<std::string, WalkerSet<MEM>> walker_sets;
  std::map<std::pair<std::string, std::string>, Wavefunction<MEM>> wavefunctions;

  // the walkers draw from stream 0 of the seed and the auxiliary fields of stage N from stream 1 + N, so that the
  // run is reproducible and the sequences are independent
  int const seed  = resolved(params.seed, "seed");
  auto walker_rng = std::make_shared<utils::RandomGenerator_t<HOST_MEMORY>>(utils::split_seed(seed, mpi->comm, 0));

  int stage_index{};
  for(auto const& stage : params.execute) {
    timers.reset_all();
    app_log(1, banner("Beginning stage initialization"));

    std::string const& walker_set_name   = block_name(stage.walker_set, "walker_set");
    std::string const& wavefunction_name = block_name(stage.wavefunction, "wavefunction");
    std::string const& hamiltonian_name  = block_name(stage.hamiltonian, "hamiltonian");
    std::string const& propagator_name   = block_name(stage.propagator, "propagator");

    WalkerSetParameters const& walker_set_params = find_block(params.walker_sets, walker_set_name, "walker_set");
    // this rank's share of the walkers; the first num_walkers % size ranks carry one more
    int const num_walkers = resolved(stage.num_walkers, "num_walkers");
    auto const [walker0, walkerN] = FairDivideBoundary(mpi->comm.rank(), num_walkers, mpi->comm.size());
    int const nwalkers = walkerN - walker0;

    auto wavefunction_for = [&](std::string const& wfn_name, std::string const& ham_name) -> Wavefunction<MEM>& {
      return construct_wavefunction<MEM>(mpi, wavefunctions, params, wfn_name, ham_name,
                                         resolved(walker_set_params.walker_type, "walker_type"), finiteT, nwalkers);
    };

    Wavefunction<MEM>& wavefunction = wavefunction_for(wavefunction_name, hamiltonian_name);

    // one walker set, propagator and estimator set per system: system 0 is the stage's own, and correlated sampling
    // adds one per entry of its "systems"
    std::vector<WalkerSet<MEM>> wsets;
    std::vector<Propagator<MEM>> propagators;
    std::vector<Estimators<MEM>> estimators;
    std::vector<Wavefunction<MEM>*> trial_wavefunctions{&wavefunction};
    // the estimators keep references to their propagators, so this vector must not reallocate
    propagators.reserve(1 + (stage.correlated_sampling ? stage.correlated_sampling->systems.size() : 0));

    // a walker set carried over from an earlier stage continues where it left off, so only a new
    // one is initialized from its source; it goes back to walker_sets after the stage
    if(auto entry = walker_sets.find(walker_set_name); entry != walker_sets.end()) {
      wsets.push_back(std::move(entry->second));
    } else {
      WalkerSetInitialGuess const guess = std::visit(
          [&](WavefunctionSource const& source) {
            return wavefunction_for(block_name(source.wavefunction, "wavefunction"), hamiltonian_name).initial_guess();
          },
          resolved(walker_set_params.from, "from"));
      wsets.emplace_back(mpi, walker_rng, walker_set_params, guess, nwalkers);
    }
    WalkerSet<MEM>& walker_set = wsets[0];
    utils::check(walker_set.get_global_target_population() == num_walkers,
                 "The walker set \"{}\" carries {} walkers over from an earlier stage, but this stage asks for "
                 "\"num_walkers\": {}.",
                 walker_set_name, walker_set.get_global_target_population(), num_walkers);
    if(finiteT) {
      walker_set.setTauStep(0); // time-slice initialized to 0
    }

    // perform runtime optimization; for finite temperature ntau is implicitly 0 here
    wavefunction.runtime_optimization(walker_set);
    wavefunction.Energy(walker_set);
    seedPseudoEnergy(walker_set);

    if(finiteT) {
      memory::buffered_array<MEM, ComplexType, 1> ovlp0(nwalkers, 0.0);
      walker_set.getProperty(OVLP, ovlp0);
      wavefunction.setLogPT0(ovlp0);
    }

    print_initial_energy(walker_set);

    RealType Eshift = averageEnergy<MEM>(*mpi, walker_set);
    if(stage.initial_Eshift) {
      app_warning("user set expert-level parameter, \"initial_Eshift\": Using user-provided initial Eshift = {} instead of initial local energy {}",
                  *stage.initial_Eshift, Eshift);
      Eshift = *stage.initial_Eshift;
    }

    // every system of a correlated sampling stage gets a field generator of its own with this seed, for identical
    // random numbers in all systems: the device generator (curand MT19937) can be neither copied nor offset
    utils::SeedType const field_seed = utils::split_seed(seed, mpi->comm, 1 + stage_index);

    // the propagator builds its 1-body propagator for stage.timestep on construction, so it
    // is built after the wavefunction has seen the walker set
    Propagator<MEM>& propagator = propagators.emplace_back(AFQMCBasePropagator<MEM>(
        find_block(params.propagators, propagator_name, "propagator"), mpi, wavefunction,
        std::make_shared<utils::RandomGenerator_t<MEM>>(field_seed), resolved(stage.timestep, "timestep")));

    // a correlated sampling stage writes system m to Stage<N>_cs<m>, and this is its system 0
    std::string const stage_group = stage.correlated_sampling ? std::format("Stage{}_cs0", stage_index)
                                                              : std::format("Stage{}", stage_index);
    estimators.emplace_back(mpi, stage_group, stage, walker_set, wavefunction, propagator, wavefunction_for);

    std::vector<RealType> Eshifts{Eshift};
    if(stage.correlated_sampling) {
      add_correlated_systems<MEM>(mpi, params, stage, stage_index, wavefunction_for, field_seed, Eshifts, wsets,
                                  propagators, estimators, trial_wavefunctions);
    }

    // free any shared windows that were abandoned during initialization
    mpi->shared_windows.collective_free_unused();

    if(finiteT) {
      run_ftafqmc<MEM>(*mpi, params.output_name, stage, Eshift, wsets[0], wavefunction, propagators[0],
                       estimators[0]);
    } else {
      run_afqmc<MEM>(*mpi, params.output_name, stage, Eshifts, wsets, propagators, estimators, trial_wavefunctions);
    }

    walker_sets.insert_or_assign(walker_set_name, std::move(wsets[0]));

    ++stage_index;
  }
}

// Instantiate
#define __inst__(M)                                                                                \
  template void execute_simulation<M>(std::shared_ptr<utils::mpi_context_t<boost::mpi3::communicator>>, \
                                      AFQMCParameters const&);

__inst__(HOST_MEMORY)
#if defined(ENABLE_DEVICE)
__inst__(DEVICE_MEMORY)
#endif

} // namespace sfqmc::afqmc
