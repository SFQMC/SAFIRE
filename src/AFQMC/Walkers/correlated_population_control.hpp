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

namespace detail {

/// Weights of every system: complex weights cw[m](n), their moduli aw(m, n) = |w_{n,m}|, the average weight a_m of
/// every system over the global population (norm[m]) and the global number of walkers.
template<MEMORY_SPACE MEM>
inline void correlated_weight_moduli(utils::mpi_context_t<>& mpi, std::vector<WalkerSet<MEM>*> const& wsets,
                                     std::vector<nda::vector<ComplexType>>& cw, nda::array<RealType, 2>& aw,
                                     std::vector<RealType>& norm, int& ntot) {
  int const M  = int(wsets.size());
  int const nw = wsets[0]->size();
  for(int m = 1; m < M; ++m) {
    utils::check(wsets[m]->size() == nw,
                 "correlated_population_control: system {} holds {} walkers on rank {}, system 0 holds {}.", m,
                 wsets[m]->size(), mpi.comm.rank(), nw);
  }
  ntot = nw;
  mpi.comm.all_reduce_in_place_n(&ntot, 1, std::plus<>{});
  cw.assign(M, nda::vector<ComplexType>(nw));
  aw = nda::array<RealType, 2>(M, nw);
  norm.assign(M, 0.0);
  for(int m = 0; m < M; ++m) {
    wsets[m]->getProperty(WEIGHT, cw[m]);
    for(int i = 0; i < nw; ++i) {
      aw(m, i) = std::abs(cw[m](i));
      norm[m] += aw(m, i);
    }
  }
  mpi.comm.all_reduce_in_place_n(norm.data(), M, std::plus<>{});
  for(int m = 0; m < M; ++m) {
    norm[m] /= RealType(ntot);
    utils::check(norm[m] > 0.0, "correlated_population_control: the total weight of system {} collapsed to 0.", m);
  }
}

} // namespace detail

/*
 * Branching and population control for correlated sampling (S. Chen, Y. Yang, M. A. Morales and S. Zhang,
 * Phys. Rev. Research 5, 043169 (2023), Sec. III and Fig. 3).
 *
 * wsets[m] holds the walkers of system m. Walker n is correlated across the systems: it is the same slot of every
 * walker set, propagated with the same auxiliary-field random numbers. All walker sets hold the same number of walkers
 * on every rank.
 *
 *  1. Every system is normalized by its own average weight a_m = <|w_{n,m}|>_n. A global factor per system leaves its
 *     estimators unchanged and keeps a system whose Eshift sits off its energy from dominating the reference weight.
 *  2. Reference weight of walker n (Eq. 6):
 *        mean:  w~_n = (1/M) sum_m |w_{n,m}| / a_m
 *        max:   w~_n = max_m |w_{n,m}| / a_m
 *        first: w~_n = |w_{n,0}| if |w_{n,0}| > safe_threshold a_0. A walker below that threshold whose normalized
 *               weight in some system exceeds safe_threshold keeps exactly one copy (Eq. 8): it is left out of the
 *               comb, and its reference weight is set to w_safe = W~_u / (N - K), the weight each copy of the comb
 *               over the other N - K walkers carries. A walker small in every system stays in the comb with
 *               w~_n = a_0 max_m |w_{n,m}| / a_m, so that such walkers can still be removed.
 *  3. One comb on the reference weights of the global population, drawn on the root (as population_control).
 *  4. Every system keeps the ratio of its weight to the reference weight (Eq. 7):
 *        w'_{n,m} = w_{p(n),m} / (w~_{p(n)} s_m),   s_m = a_m (mean, max), 1 (first),
 *     where p(n) is the parent of copy n; the weight W~/N that the comb gives every copy is common to all walkers and
 *     all systems and is dropped. The expected weight carried by the copies of walker n in system m is w_{n,m} for any
 *     reference weight that is positive wherever some w_{n,m} is, which all choices above are. For mean and max the
 *     division by a_m returns every system to weights ~1, as population_control does; otherwise the weight scale
 *     would drift from comb to comb into the per-system weight bound. With M = 1 and first (and no walker below the
 *     threshold) this is population_control.
 *
 * Returns the correlation metric Q of Eq. 9, evaluated on the normalized weights x_{n,m} = |w_{n,m}|/a_m before the
 * comb, Q = (1/N) sum_n sqrt(M sum_m x_{n,m}^2 / (sum_m x_{n,m})^2 - 1); 0 when all systems carry the same weights.
 * Collective over mpi.comm.
 */
template<MEMORY_SPACE MEM>
inline RealType correlated_population_control(utils::mpi_context_t<>& mpi, utils::HostRandomGenerator& rng,
                                              std::vector<WalkerSet<MEM>*> const& wsets,
                                              CorrelatedSamplingParameters const& params) {
  using nda::range;
  int const M  = int(wsets.size());
  int const nw = wsets[0]->size();
  std::vector<nda::vector<ComplexType>> cw;
  nda::array<RealType, 2> aw;
  std::vector<RealType> norm;
  int ntot = 0;
  detail::correlated_weight_moduli(mpi, wsets, cw, aw, norm, ntot);

  // 2. reference weights, and Q on the normalized weights
  CSReferenceWeight const reference = params.reference_weight;
  nda::vector<RealType> ref(nw);
  nda::vector<int> safe(nw);
  safe() = 0;
  RealType qsum = 0.0;
  for(int i = 0; i < nw; ++i) {
    RealType s1 = 0.0, s2 = 0.0, mx = 0.0;
    for(int m = 0; m < M; ++m) {
      RealType const x = aw(m, i) / norm[m];
      s1 += x;
      s2 += x * x;
      mx = std::max(mx, x);
    }
    if(s1 > 0.0) {
      qsum += std::sqrt(std::max(0.0, M * s2 / (s1 * s1) - 1.0));
    }
    switch(reference) {
      case CSReferenceWeight::mean: ref(i) = s1 / M; break;
      case CSReferenceWeight::max: ref(i) = mx; break;
      case CSReferenceWeight::first:
        if(aw(0, i) > params.safe_threshold * norm[0]) {
          ref(i) = aw(0, i);
        } else if(mx > params.safe_threshold) {
          safe(i) = 1; // Eq. 8: small in the first system, not in another one
        } else {
          ref(i) = norm[0] * mx; // small in every system: an ordinary comb candidate, positive if any weight is
        }
        break;
    }
  }
  mpi.comm.all_reduce_in_place_n(&qsum, 1, std::plus<>{});

  // Eq. 8: reference weight of the walkers kept out of the comb
  if(reference == CSReferenceWeight::first) {
    RealType ks[2] = {0.0, 0.0}; // K, and the sum of the reference weights of the other walkers
    for(int i = 0; i < nw; ++i) {
      ks[0] += safe(i);
      ks[1] += safe(i) ? 0.0 : ref(i);
    }
    mpi.comm.all_reduce_in_place_n(ks, 2, std::plus<>{});
    if(ks[0] > 0.0) {
      RealType const wsafe = (ks[0] < ntot && ks[1] > 0.0) ? ks[1] / (ntot - ks[0]) : norm[0];
      for(int i = 0; i < nw; ++i) {
        if(safe(i)) {
          ref(i) = wsafe;
        }
      }
    }
  }

  // 3. one comb on the global population; the safe walkers get one copy each and the comb places the other copies
  std::vector<int> counts = mpi.comm.all_gather_value(nw);
  std::vector<int> displs(counts.size());
  std::exclusive_scan(counts.begin(), counts.end(), displs.begin(), 0);
  nda::vector<RealType> all_ref(mpi.comm.root() ? ntot : 0);
  nda::vector<int> all_safe(mpi.comm.root() ? ntot : 0);
  mpi.comm.gatherv_n(ref.data(), nw, all_ref.data(), counts.data(), displs.data(), 0);
  mpi.comm.gatherv_n(safe.data(), nw, all_safe.data(), counts.data(), displs.data(), 0);
  nda::vector<int> offspring(ntot);
  if(mpi.comm.root()) {
    int const nsafe = int(std::count(all_safe.begin(), all_safe.end(), 1));
    if(nsafe == 0) {
      offspring = comb(rng, std::move(all_ref), ntot);
    } else if(nsafe == ntot) {
      offspring() = 1;
    } else {
      nda::vector<RealType> rest(ntot - nsafe);
      for(int i = 0, k = 0; i < ntot; ++i) {
        if(!all_safe(i)) {
          rest(k++) = all_ref(i);
        }
      }
      nda::vector<int> const off_rest = comb(rng, std::move(rest), ntot - nsafe);
      for(int i = 0, k = 0; i < ntot; ++i) {
        offspring(i) = all_safe(i) ? 1 : off_rest(k++);
      }
    }
  }
  mpi.broadcast(offspring);

  // 4. weight ratios to the reference weight, carried to the copies by the walker exchange; a walker with zero
  //    reference weight (zero weight in every system) gets no copies
  bool const normalize = (reference == CSReferenceWeight::mean || reference == CSReferenceWeight::max);
  for(int m = 0; m < M; ++m) {
    RealType const s = normalize ? norm[m] : 1.0;
    nda::vector<ComplexType> buf(nw);
    for(int i = 0; i < nw; ++i) {
      buf(i) = ref(i) > 0.0 ? cw[m](i) / (ref(i) * s) : ComplexType(0.0);
    }
    wsets[m]->setProperty(WEIGHT, buf);
    swap_walkers_async(mpi, *wsets[m], offspring, counts);

    // the last completed step's history entry holds the same weight
    if(int nhist = wsets[m]->HistoryBufferLength(); nhist > 0) {
      wsets[m]->getProperty(WEIGHT, buf);
      int his_pos  = (wsets[m]->getHistoryPos() + nhist - 1) % nhist;
      auto history = wsets[m]->getWeightHistory();
      history(range(nw), his_pos) = buf;
    }
  }

  return qsum / RealType(ntot);
}

} // namespace sfqmc::afqmc
