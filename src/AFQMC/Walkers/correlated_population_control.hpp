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

#include <algorithm>
#include <cmath>
#include <functional>
#include <numeric>
#include <vector>

#include "AFQMC/parameters.hpp"
#include "AFQMC/Walkers/population_control.hpp"

namespace sfqmc::afqmc {

/*
 * Reference weight of every local walker for correlated_population_control (S. Chen, Y. Yang, M. A. Morales and
 * S. Zhang, Phys. Rev. Research 5, 043169 (2023), Eq. 6), from its normalized weights x_{n,m} = |w_{n,m}| / a_m in
 * every system, with abs_weights(m, n) = |w_{n,m}| and a_m = norm[m] the average weight of system m over the global
 * population:
 *    mean:  w~_n = (1/M) sum_m x_{n,m}
 *    rms:   w~_n = sqrt((1/M) sum_m x_{n,m}^2)
 *    max:   w~_n = max_m x_{n,m}
 * Every choice is positive wherever some w_{n,m} is.
 */
inline nda::vector<RealType> reference_weights(nda::array_const_view<RealType, 2> abs_weights,
                                               std::vector<RealType> const& norm, CSReferenceWeight reference) {
  int const M  = int(abs_weights.extent(0));
  int const nw = int(abs_weights.extent(1));
  nda::vector<RealType> ref(nw);
  for(int i = 0; i < nw; ++i) {
    RealType sum = 0.0, sum2 = 0.0, mx = 0.0;
    for(int m = 0; m < M; ++m) {
      RealType const x = abs_weights(m, i) / norm[m];
      sum += x;
      sum2 += x * x;
      mx = std::max(mx, x);
    }
    switch(reference) {
      case CSReferenceWeight::mean: ref(i) = sum / M; break;
      case CSReferenceWeight::rms: ref(i) = std::sqrt(sum2 / M); break;
      case CSReferenceWeight::max: ref(i) = mx; break;
    }
  }
  return ref;
}

/*
 * Branching and population control for correlated sampling (Chen et al., Sec. III and Fig. 3).
 *
 * wsets[m] holds the walkers of system m. Walker n is correlated across the systems: it is the same slot of every
 * walker set, propagated with the same auxiliary-field random numbers. All walker sets hold the same number of walkers
 * on every rank.
 *
 *  1. Every system is normalized by its own average weight a_m = <|w_{n,m}|>_n. A global factor per system leaves its
 *     estimators unchanged and keeps a system whose Eshift sits off its energy from dominating the reference weight.
 *  2. Reference weight w~_n of walker n from its normalized weights in every system (reference_weights, Eq. 6).
 *  3. One comb on the reference weights of the global population, drawn on the root (as population_control).
 *  4. Every system keeps the ratio of its weight to the reference weight (Eq. 7):
 *        w'_{n,m} = w_{p(n),m} / (w~_{p(n)} a_m),
 *     where p(n) is the parent of copy n; the weight W~/N that the comb gives every copy is common to all walkers and
 *     all systems and is dropped. The expected weight carried by the copies of walker n in system m is w_{n,m} for any
 *     reference weight that is positive wherever some w_{n,m} is, which every choice of reference_weights is. The
 *     division by a_m returns every system to weights ~1, as population_control does; otherwise the weight scale
 *     would drift from comb to comb into the per-system weight bound. With M = 1 this is population_control, up to
 *     rounding.
 *
 * Collective over mpi.comm.
 */
template<MEMORY_SPACE MEM>
inline void correlated_population_control(utils::mpi_context_t<>& mpi, utils::HostRandomGenerator& rng,
                                          std::vector<WalkerSet<MEM>>& wsets,
                                          CorrelatedSamplingParameters const& params) {
  using nda::range;
  int const M  = int(wsets.size());
  int const nw = wsets[0].size();
  for(int m = 1; m < M; ++m) {
    utils::check(wsets[m].size() == nw,
                 "correlated_population_control: system {} holds {} walkers on rank {}, system 0 holds {}.", m,
                 wsets[m].size(), mpi.comm.rank(), nw);
  }
  std::vector<int> counts = mpi.comm.all_gather_value(nw);
  int const ntot          = std::accumulate(counts.begin(), counts.end(), 0);

  // 1. weights of every system, and their average modulus a_m over the global population
  nda::array<ComplexType, 2> complex_weights(M, nw);
  nda::array<RealType, 2> abs_weights(M, nw);
  std::vector<RealType> norm(M, 0.0);
  for(int m = 0; m < M; ++m) {
    wsets[m].getProperty(WEIGHT, complex_weights(m, range::all));
    for(int i = 0; i < nw; ++i) {
      abs_weights(m, i) = std::abs(complex_weights(m, i));
      norm[m] += abs_weights(m, i);
    }
  }
  mpi.comm.all_reduce_in_place_n(norm.data(), M, std::plus<>{});
  for(int m = 0; m < M; ++m) {
    norm[m] /= ntot;
    utils::check(norm[m] > 0.0, "correlated_population_control: the total weight of system {} collapsed to 0.", m);
  }

  // 2. reference weight of every walker
  nda::vector<RealType> const ref = reference_weights(abs_weights, norm, params.reference_weight);

  // 3. one comb on the global population
  nda::vector<int> const offspring = global_comb(mpi, rng, ref, counts);

  // 4. weight ratios to the reference weight, carried to the copies by the walker exchange; a walker with zero
  //    reference weight (zero weight in every system) gets no copies
  for(int m = 0; m < M; ++m) {
    nda::vector<ComplexType> buf(nw);
    for(int i = 0; i < nw; ++i) {
      buf(i) = ref(i) > 0.0 ? complex_weights(m, i) / (ref(i) * norm[m]) : 0.0;
    }
    wsets[m].setProperty(WEIGHT, buf);
    swap_walkers_async(mpi, wsets[m], offspring, counts);
    store_last_weight_history(wsets[m]);
  }
}

} // namespace sfqmc::afqmc
