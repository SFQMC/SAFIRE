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

#include <algorithm>
#include <chrono>
#include <cmath>
#include <format>
#include <functional>
#include <string>
#include <vector>

#include "config.h"
#include "utilities/memory_utils.hpp"

#include "AFQMC/config.h"
#include "AFQMC/Drivers/average_energy.hpp"
#include "AFQMC/Drivers/run_afqmc.hpp"
#include "AFQMC/Utilities/AFQMCTimer.h"
#include "AFQMC/Walkers/correlated_population_control.hpp"
#include "IO/app_loggers.h"
#include "IO/banner.hpp"

namespace sfqmc::afqmc {

template<MEMORY_SPACE MEM>
void reset_correlated_systems(std::vector<WalkerSet<MEM>>& wsets, std::vector<Wavefunction<MEM>*> const& wavefunctions) {
  int const M  = int(wsets.size());
  int const nw = wsets[0].size();
  nda::array<ComplexType, 1> log_ovlp0(nw), log_ovlp(nw), weight(nw);
  wsets[0].getProperty(OVLP, log_ovlp0);
  for(int m = 1; m < M; ++m) {
    wsets[m] = wsets[0];
    wavefunctions[m]->Energy(wsets[m]);
    wsets[m].getProperty(OVLP, log_ovlp);
    wsets[m].getProperty(WEIGHT, weight);
    for(int i = 0; i < nw; ++i) {
      weight(i) *= std::exp((log_ovlp(i) - log_ovlp0(i)).real());
    }
    wsets[m].setProperty(WEIGHT, weight);
    // the hybrid pseudo energy restarts from this system's local energy
    seedPseudoEnergy(wsets[m]);
  }
}

template<MEMORY_SPACE MEM>
RealType correlation_metric(utils::mpi_context_t<boost::mpi3::communicator>& mpi,
                            std::vector<WalkerSet<MEM>> const& wsets) {
  int const M    = int(wsets.size());
  int const nw   = wsets[0].size();
  int const ntot = mpi.comm.all_reduce_value(nw);
  nda::array<ComplexType, 1> weight(nw);
  nda::array<RealType, 2> abs_weights(M, nw);
  std::vector<RealType> norm(M, 0.0);
  for(int m = 0; m < M; ++m) {
    wsets[m].getProperty(WEIGHT, weight);
    for(int i = 0; i < nw; ++i) {
      abs_weights(m, i) = std::abs(weight(i));
      norm[m] += abs_weights(m, i);
    }
  }
  mpi.comm.all_reduce_in_place_n(norm.data(), M, std::plus<>{});
  for(int m = 0; m < M; ++m) {
    norm[m] /= ntot;
  }

  RealType q = 0.0;
  for(int i = 0; i < nw; ++i) {
    RealType s1 = 0.0, s2 = 0.0;
    for(int m = 0; m < M; ++m) {
      RealType const x = abs_weights(m, i) / norm[m];
      s1 += x;
      s2 += x * x;
    }
    if(s1 > 0.0) {
      q += std::sqrt(std::max(0.0, M * s2 / (s1 * s1) - 1.0));
    }
  }
  mpi.comm.all_reduce_in_place_n(&q, 1, std::plus<>{});
  return q / ntot;
}

template<MEMORY_SPACE MEM>
void run_afqmc(utils::mpi_context_t<boost::mpi3::communicator>& mpi,
               std::string const& output_name,
               ExecuteParameters const& exec,
               std::vector<RealType> Eshift,
               std::vector<WalkerSet<MEM>>& wsets,
               std::vector<Propagator<MEM>>& propagators,
               std::vector<Estimators<MEM>>& estimators,
               std::vector<Wavefunction<MEM>*> const& wavefunctions) {
  int const M    = int(wsets.size());
  auto const& cs = exec.correlated_sampling;
  utils::check(cs || M == 1, "run_afqmc: {} systems, but the stage has no \"correlated_sampling\" block.", M);
  int const reset_interval = cs ? cs->reset_interval : 0;

  app_log(1, banner("Beginning AFQMC calculation"));
  if(cs) {
    app_log(1, "Correlated sampling: {} systems, reference weight: {}, reset interval: {}", M,
            nlohmann::json(cs->reference_weight).get<std::string>(),
            reset_interval > 0 ? std::to_string(reset_interval) + " steps" : std::string("none"));
    for(int m = 0; m < M; ++m) {
      app_log(1, "  system {}: initial weight {}, walkers {}, Eshift {}", m, wsets[m].GlobalWeight(),
              wsets[m].GlobalPopulation(), Eshift[m]);
    }
  } else {
    app_log(1, "Initial weight and number of walkers: {}, {}", wsets[0].GlobalWeight(), wsets[0].GlobalPopulation());
    app_log(1, "Initial Eshift: {} ", Eshift[0]);
  }

  const int steps             = resolved(exec.steps, "steps");
  const int log_interval      = std::max(1, steps / 100);
  const int step_format_width = int(std::to_string(steps).size());

  const double Eshift_relaxation_factor = resolved(exec.Eshift_relaxation_factor, "Eshift_relaxation_factor");

  struct LogColumns {
    int clock, step, energy, difference, q;
  };
  // wall clock, step and energy in three equal columns tiling the full rule width
  constexpr LogColumns plain_columns{.clock = 25, .step = 25, .energy = 25, .difference = 0, .q = 0};
  constexpr LogColumns correlated_columns{.clock = 19, .step = 16, .energy = 11, .difference = 19, .q = 10};

  LogColumns const col = cs ? correlated_columns : plain_columns;
  int const log_width  = col.clock + col.step + col.energy + (M - 1) * col.difference + col.q;

  std::string head =
      std::format("{:<{}}{:>{}}{:>{}}", "Wall clock", col.clock, "Step", col.step, "Energy", col.energy);
  for(int m = 1; m < M; ++m) {
    head += std::format("{:>{}}", std::format("E[{}]-E[0]", m), col.difference);
  }
  if(cs) {
    head += std::format("{:>{}}", "Q", col.q);
  }
  app_log(2, hrule(log_width));
  app_log(2, "{}", head);
  app_log(2, hrule(log_width));

  std::string const results_filename = std::format("{}.results.h5", output_name);
  auto last_checkpoint               = std::chrono::steady_clock::now();

  RealType qsum = 0.0;
  int qcount    = 0;
  int nreset    = 0;
  for(int step = 0; step < steps; ++step) {
    auto step_time = timers.step.start();
    for(int m = 0; m < M; ++m) {
      propagators[m].Propagate(wsets[m], Eshift[m]);
    }

    if(step % exec.walker_ortho_interval == 0) {
      auto ortho_time = timers.ortho.start();
      for(int m = 0; m < M; ++m) {
        propagators[m].Orthogonalize(wsets[m]);
      }
      ortho_time.stop();
    }

    if(step % exec.population_control_interval == 0) {
      auto popcontrol_time = timers.popcontrol.start();
      if(cs) {
        qsum += correlation_metric(mpi, wsets);
        ++qcount;
        correlated_population_control(mpi, *wsets[0].getRNG(), wsets, *cs);
      } else {
        population_control(mpi, *wsets[0].getRNG(), wsets[0]);
      }
      popcontrol_time.stop();
    }

    if(step >= exec.equilibration_steps) {
      // every estimator is offered every step and decides for itself whether this is one of
      // its own; one that skips a step does no work on it
      for(int m = 0; m < M; ++m) {
        estimators[m].measure(mpi, step, wsets[m]);
      }
    } else {
      for(int m = 0; m < M; ++m) {
        Eshift[m] += Eshift_relaxation_factor * (propagators[m].growthEnergy() - Eshift[m]);
      }
      // back propagation starts its first window here, rather than at the stale anchor its
      // constructor took before equilibration
      if(step == exec.equilibration_steps - 1) {
        for(int m = 0; m < M; ++m) {
          estimators[m].equilibrated(step, wsets[m]);
        }
      }
    }

    // dynamic reset (Chen et al., Fig. 4) after the measurement of every reset_interval-th step after
    // equilibration; the measurement of step s belongs to window (s - equilibration_steps) / reset_interval
    if(reset_interval > 0 && step >= exec.equilibration_steps &&
       (step - exec.equilibration_steps + 1) % reset_interval == 0 && step < steps - 1) {
      reset_correlated_systems(wsets, wavefunctions);
      ++nreset;
    }

    if(step % log_interval == 0 || step == steps - 1) {
      const double e0 = propagators[0].growthEnergy();
      const auto now  = std::chrono::current_zone()->to_local(
          std::chrono::floor<std::chrono::seconds>(std::chrono::system_clock::now()));

      // app_log formats through spdlog's bundled fmt, which has no chrono formatter here,
      // so the timestamp is rendered by std::format and passed on as a string
      std::string row = std::format("{:<{}}{:>{}}{:>{}}", std::format("{:%F %T}", now), col.clock,
                                    std::format("{:>{}}/{}", step + 1, step_format_width, steps), col.step,
                                    std::format("{:#.{}g}", e0, cs ? 5 : 15), col.energy);
      for(int m = 1; m < M; ++m) {
        row += std::format("{:>{}}", std::format("{:.10f}", propagators[m].growthEnergy() - e0), col.difference);
      }
      if(cs) {
        row += std::format("{:>{}}", std::format("{:.5f}", qcount > 0 ? qsum / qcount : 0.0), col.q);
        qsum   = 0.0;
        qcount = 0;
      }
      app_log(2, "{}", row);
    }

    // the measurements live on the root, so only it writes and the other ranks carry on
    if(mpi.comm.root() && exec.checkpoint_time > 0 &&
       std::chrono::steady_clock::now() - last_checkpoint > std::chrono::duration<double>(exec.checkpoint_time)) {
      for(auto& est : estimators) {
        est.write(results_filename);
      }
      last_checkpoint = std::chrono::steady_clock::now();
    }

    // resize stack pointers to match maximum buffer use
    utils::resize_nda_static_allocator();
  }
  app_log(2, hrule(log_width));
  if(reset_interval > 0) {
    app_log(1, "Correlated sampling: {} resets of systems 1..{} from system 0.", nreset, M - 1);
  }

  if(mpi.comm.root()) {
    for(auto& est : estimators) {
      est.write(results_filename);
    }
    app_log(1, "Results written to '{}'.", results_filename);
  }

  for(int m = 0; m < M; ++m) {
    propagators[m].printBoundStatistics(Eshift[m]);
  }

  if(mpi.comm.root()) {
    timers.print_all();
  }

  app_log(1, banner("Finished AFQMC calculation"));
}

// Instantiate
#define __inst__(M)                                                                                            \
  template void reset_correlated_systems<M>(std::vector<WalkerSet<M>>&, std::vector<Wavefunction<M>*> const&); \
  template RealType correlation_metric<M>(utils::mpi_context_t<boost::mpi3::communicator>&,                     \
                                          std::vector<WalkerSet<M>> const&);                                    \
  template void run_afqmc<M>(utils::mpi_context_t<boost::mpi3::communicator>&, std::string const&,             \
                             ExecuteParameters const&, std::vector<RealType>, std::vector<WalkerSet<M>>&,      \
                             std::vector<Propagator<M>>&, std::vector<Estimators<M>>&,                         \
                             std::vector<Wavefunction<M>*> const&);

__inst__(HOST_MEMORY)
#if defined(ENABLE_DEVICE)
__inst__(DEVICE_MEMORY)
#endif

} // namespace sfqmc::afqmc
