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

#include <algorithm>
#include <chrono>
#include <deque>
#include <format>
#include <memory>
#include <string>
#include <vector>

#include "config.h"
#include "utilities/memory_utils.hpp"

#include "AFQMC/config.h"
#include "AFQMC/Drivers/average_energy.hpp"
#include "AFQMC/Drivers/run_afqmc_correlated.hpp"
#include "AFQMC/parameter_defaults.hpp"
#include "AFQMC/Propagators/AFQMCBasePropagator.h"
#include "AFQMC/Utilities/AFQMCTimer.h"
#include "AFQMC/Walkers/correlated_population_control.hpp"
#include "IO/app_loggers.h"
#include "IO/banner.hpp"

namespace sfqmc::afqmc {

template<MEMORY_SPACE MEM>
void reset_correlated_systems(std::vector<WalkerSet<MEM>*> const& wsets,
                              std::vector<Wavefunction<MEM>*> const& wavefunctions) {
  int const M  = int(wsets.size());
  int const nw = wsets[0]->size();
  nda::array<ComplexType, 1> log_ovlp0(nw), log_ovlp(nw), weight(nw);
  wsets[0]->getProperty(OVLP, log_ovlp0);
  for(int m = 1; m < M; ++m) {
    *wsets[m] = *wsets[0];
    wavefunctions[m]->Energy(*wsets[m]);
    wsets[m]->getProperty(OVLP, log_ovlp);
    wsets[m]->getProperty(WEIGHT, weight);
    for(int i = 0; i < nw; ++i) {
      weight(i) *= std::exp((log_ovlp(i) - log_ovlp0(i)).real());
    }
    wsets[m]->setProperty(WEIGHT, weight);
    // the hybrid pseudo energy restarts from this system's local energy
    seedPseudoEnergy(*wsets[m]);
  }
}

namespace {

/// The projection of all systems; wsets[m], propagators[m], estimators[m] and wavefunctions[m] belong to system m.
template<MEMORY_SPACE MEM>
void propagate_correlated(utils::mpi_context_t<boost::mpi3::communicator>& mpi,
                          std::vector<std::string> const& output_names,
                          ExecuteParameters const& exec,
                          std::vector<RealType> Eshift,
                          std::vector<WalkerSet<MEM>*> const& wsets,
                          std::vector<Propagator<MEM>*> const& propagators,
                          std::vector<Estimators<MEM>*> const& estimators,
                          std::vector<Wavefunction<MEM>*> const& wavefunctions) {
  int const M = int(wsets.size());
  CorrelatedSamplingParameters const& cs = *exec.correlated_sampling;
  int const reset_interval              = cs.reset_interval;

  app_log(1, banner("Beginning correlated sampling AFQMC calculation"));
  app_log(1, "Systems: {}, reference weight: {}, reset interval: {}", M,
          nlohmann::json(cs.reference_weight).get<std::string>(),
          reset_interval > 0 ? std::to_string(reset_interval) + " steps" : std::string("none"));
  for(int m = 0; m < M; ++m) {
    app_log(1, "  system {}: initial weight {}, walkers {}, Eshift {}", m, wsets[m]->GlobalWeight(),
            wsets[m]->GlobalPopulation(), Eshift[m]);
  }

  const int steps                       = resolved(exec.steps, "steps");
  const RealType timestep               = resolved(exec.timestep, "timestep");
  const int log_interval                = std::max(1, steps / 100);
  const int step_format_width           = int(std::to_string(steps).size());
  const double Eshift_relaxation_factor = resolved(exec.Eshift_relaxation_factor, "Eshift_relaxation_factor");

  // run_afqmc's columns (wall clock, step, energy of system 0), then E_m - E_0 of every further system and the
  // correlation metric Q averaged over the population controls since the last row
  constexpr int log_col = default_banner_width / 3;
  int const log_width   = (M + 3) * log_col;
  app_log(2, hrule(log_width));
  {
    std::string head = std::format("{:<{}}{:>{}}{:>{}}", "Wall clock", log_col, "Step", log_col, "Energy[0]", log_col);
    for(int m = 1; m < M; ++m) {
      head += std::format("{:>{}}", std::format("E[{}]-E[0]", m), log_col);
    }
    head += std::format("{:>{}}", "Q", log_col);
    app_log(2, "{}", head);
  }
  app_log(2, hrule(log_width));

  RealType qsum = 0.0;
  int qcount    = 0;
  int nreset    = 0;
  for(int step = 0; step < steps; ++step) {
    auto step_time = timers.step.start();
    for(int m = 0; m < M; ++m) {
      propagators[m]->Propagate(*wsets[m], Eshift[m]);
    }

    if(step % exec.walker_ortho_interval == 0) {
      auto ortho_time = timers.ortho.start();
      for(int m = 0; m < M; ++m) {
        propagators[m]->Orthogonalize(*wsets[m]);
      }
      ortho_time.stop();
    }

    if(step % exec.population_control_interval == 0) {
      auto popcontrol_time = timers.popcontrol.start();
      qsum += correlated_population_control(mpi, *wsets[0]->getRNG(), wsets, cs);
      ++qcount;
      popcontrol_time.stop();
    }

    if(step >= exec.equilibration_steps) {
      for(int m = 0; m < M; ++m) {
        estimators[m]->measure(mpi, step, *wsets[m]);
      }
    } else {
      for(int m = 0; m < M; ++m) {
        Eshift[m] += Eshift_relaxation_factor * (averagePseudoEnergy(mpi, *wsets[m], timestep) - Eshift[m]);
      }
      if(step == exec.equilibration_steps - 1) {
        for(int m = 0; m < M; ++m) {
          estimators[m]->equilibrated(step, *wsets[m]);
        }
      }
    }

    // dynamic reset (Chen et al., Fig. 4) after the measurement of every reset_interval-th step after equilibration;
    // the measurement of step s belongs to window (s - equilibration_steps) / reset_interval
    if(reset_interval > 0 && step >= exec.equilibration_steps &&
       (step - exec.equilibration_steps + 1) % reset_interval == 0 && step < steps - 1) {
      reset_correlated_systems(wsets, wavefunctions);
      ++nreset;
    }

    if(step % log_interval == 0 || step == steps - 1) {
      const double e0 = averagePseudoEnergy(mpi, *wsets[0], timestep);
      const auto now  = std::chrono::current_zone()->to_local(
          std::chrono::floor<std::chrono::seconds>(std::chrono::system_clock::now()));
      // app_log formats through spdlog's bundled fmt, which has no chrono formatter here,
      // so the timestamp is rendered by std::format and passed on as a string
      std::string row = std::format("{:<{}}{:>{}}{:>{}}", std::format("{:%F %T}", now), log_col,
                                    std::format("{:>{}}/{}", step + 1, step_format_width, steps), log_col,
                                    std::format("{:#.15g}", e0), log_col);
      for(int m = 1; m < M; ++m) {
        row += std::format("{:>{}}", std::format("{:#.10g}", averagePseudoEnergy(mpi, *wsets[m], timestep) - e0),
                           log_col);
      }
      row += std::format("{:>{}}", std::format("{:.5f}", qcount > 0 ? qsum / qcount : 0.0), log_col);
      app_log(2, "{}", row);
      qsum   = 0.0;
      qcount = 0;
    }

    utils::resize_nda_static_allocator();
  }
  app_log(2, hrule(log_width));
  if(reset_interval > 0) {
    app_log(1, "Correlated sampling: {} resets of systems 1..{} from system 0.", nreset, M - 1);
  }

  if(mpi.comm.root()) {
    for(int m = 0; m < M; ++m) {
      std::string results_filename = std::format("{}.results.h5", output_names[m]);
      estimators[m]->write(results_filename);
      app_log(1, "Results of system {} written to '{}'.", m, results_filename);
    }
  }

  for(int m = 0; m < M; ++m) {
    propagators[m]->printBoundStatistics(Eshift[m]);
  }

  if(mpi.comm.root()) {
    timers.print_all();
  }

  app_log(1, banner("Finished correlated sampling AFQMC calculation"));
}

} // namespace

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
                          std::shared_ptr<utils::RandomGenerator_t<MEM>> const& field_rng) {
  auto const& systems                = stage.correlated_sampling->systems;
  int const M                        = int(systems.size()) + 1;
  std::string const& propagator_name = block_name(stage.propagator, "propagator");

  // the systems m >= 1; the driver keeps pointers to them, and a deque never moves its elements as it grows
  std::deque<WalkerSet<MEM>> cs_walker_sets;
  std::deque<Propagator<MEM>> cs_propagators;
  std::deque<Estimators<MEM>> cs_estimators;
  std::vector<WalkerSet<MEM>*> wsets{&walker_set};
  std::vector<Propagator<MEM>*> propagators{&propagator};
  std::vector<Estimators<MEM>*> estimator_sets{&estimators};
  std::vector<Wavefunction<MEM>*> wavefunctions{&wavefunction};
  std::vector<std::string> output_names{params.output_name};
  int max_ncv = wavefunction.number_of_cholesky_vectors();

  for(int m = 1; m < M; ++m) {
    auto const& system          = systems[m - 1];
    std::string const& ham_name = block_name(system.hamiltonian, "hamiltonian");
    std::string const& wfn_name = block_name(system.wavefunction, "wavefunction");
    app_log(1, section(std::format("Correlated system {}: hamiltonian \"{}\", wavefunction \"{}\"", m, ham_name,
                                   wfn_name)));
    Wavefunction<MEM>& wfn_m = wavefunction_for(wfn_name, ham_name);
    max_ncv                  = std::max(max_ncv, wfn_m.number_of_cholesky_vectors());

    WalkerSet<MEM>& wset_m = cs_walker_sets.emplace_back(walker_set);
    wfn_m.runtime_optimization(wset_m);

    // a copy of the field generator in the same state: identical auxiliary-field random numbers in every system
    auto field_rng_m        = std::make_shared<utils::RandomGenerator_t<MEM>>(*field_rng);
    Propagator<MEM>& prop_m = cs_propagators.emplace_back(AFQMCBasePropagator<MEM>(
        find_block(params.propagators, propagator_name, "propagator"), mpi, wfn_m, field_rng_m,
        resolved(stage.timestep, "timestep")));

    // the estimators take what they need from the stage parameters on construction
    ExecuteParameters stage_m = stage;
    if(stage_m.estimators.energy) {
      stage_m.estimators.energy->wavefunction = wfn_name;
      stage_m.estimators.energy->hamiltonian  = ham_name;
    }
    Estimators<MEM>& est_m = cs_estimators.emplace_back(mpi, stage_index, stage_m, wset_m, wfn_m, prop_m,
                                                        wavefunction_for);

    wsets.push_back(&wset_m);
    propagators.push_back(&prop_m);
    estimator_sets.push_back(&est_m);
    wavefunctions.push_back(&wfn_m);
    output_names.push_back(std::format("{}_cs{}", params.output_name, m));
  }

  // every system m >= 1 starts as after a reset: system 0's walkers, reweighted to its own trial wavefunction, with
  // its own local energies
  reset_correlated_systems(wsets, wavefunctions);
  std::vector<RealType> Eshifts{Eshift};
  for(int m = 1; m < M; ++m) {
    Eshifts.push_back(stage.initial_Eshift ? *stage.initial_Eshift : averageEnergy<MEM>(*mpi, *wsets[m]));
  }

  // every propagator draws the same number of random numbers per walker and step
  for(auto* prop : propagators) {
    prop->set_rng_block_size(max_ncv);
  }
  mpi->shared_windows.collective_free_unused();

  propagate_correlated<MEM>(*mpi, output_names, stage, Eshifts, wsets, propagators, estimator_sets, wavefunctions);
}

// host memory only: execute_simulation runs correlated sampling stages for CPU runs
template void reset_correlated_systems<HOST_MEMORY>(std::vector<WalkerSet<HOST_MEMORY>*> const&,
                                                    std::vector<Wavefunction<HOST_MEMORY>*> const&);
template void run_afqmc_correlated<HOST_MEMORY>(
    std::shared_ptr<utils::mpi_context_t<boost::mpi3::communicator>>, AFQMCParameters const&,
    ExecuteParameters const&, int, RealType, WalkerSet<HOST_MEMORY>&, Wavefunction<HOST_MEMORY>&,
    Propagator<HOST_MEMORY>&, Estimators<HOST_MEMORY>&, WavefunctionLookup<HOST_MEMORY> const&,
    std::shared_ptr<utils::RandomGenerator_t<HOST_MEMORY>> const&);

} // namespace sfqmc::afqmc
