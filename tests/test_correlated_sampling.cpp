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

#undef NDEBUG

#include "catch2/catch_test_macros.hpp"

#include "config.h"
#include "AFQMC/Drivers/run_afqmc_correlated.hpp"
#include "AFQMC/execute.hpp"
#include "AFQMC/Hamiltonians/Hamiltonian.hpp"
#include "AFQMC/parameter_defaults.hpp"
#include "AFQMC/parameters.hpp"
#include "AFQMC/Propagators/AFQMCBasePropagator.h"
#include "AFQMC/Propagators/Propagator.hpp"
#include "AFQMC/Utilities/readWfn.h"
#include "AFQMC/Walkers/correlated_population_control.hpp"
#include "AFQMC/Walkers/WalkerSet.hpp"
#include "AFQMC/Wavefunctions/Wavefunction.hpp"
#include "test_common.hpp"
#include "utilities/check.hpp"
#include "utilities/Random.hpp"

#include <cmath>
#include <format>
#include <optional>
#include <string>
#include <vector>

#include "nda/h5.hpp"
#include "nda/nda.hpp"

namespace sfqmc
{
using namespace afqmc;

namespace
{

std::string ham_file() { return utils::unit_test_base() + "square_4x4_hubbard_nup5_ndn5/ham_collinear_cont_spin.h5"; }
std::string wfn_file() { return utils::unit_test_base() + "square_4x4_hubbard_nup5_ndn5/uhf_U0.1_wfn_nup5_ndn5.h5"; }

/// One stage on the 4x4 Hubbard model (continuous spin fields), optionally with a correlated second system that
/// reads the same Hamiltonian and trial wavefunction as the stage itself.
AFQMCParameters stage_params(int nwalk, std::optional<CorrelatedSamplingParameters> cs)
{
  AFQMCParameters params{};
  params.seed          = 463;
  params.hamiltonians  = {HamiltonianParameters{.name = "ham", .filename = ham_file()},
                          HamiltonianParameters{.name = "ham_copy", .filename = ham_file()}};
  params.wavefunctions = {WavefunctionParameters{.name = "wfn", .filename = wfn_file()},
                          WavefunctionParameters{.name = "wfn_copy", .filename = wfn_file()}};
  params.execute       = {ExecuteParameters{.wavefunction = std::string{"wfn"},
                                            .hamiltonian  = std::string{"ham"},
                                            .steps = 60, .equilibration_steps = 10,
                                            .timestep = 0.01, .num_walkers = nwalk}};
  params.execute[0].population_control_interval = 1;
  params.execute[0].measure_interval            = 1;
  params.execute[0].correlated_sampling         = std::move(cs);
  return params;
}

CorrelatedSamplingParameters identical_system(CSReferenceWeight reference, int reset_interval)
{
  return CorrelatedSamplingParameters{
      .systems          = {CorrelatedSystemParameters{.hamiltonian  = std::string{"ham_copy"},
                                                      .wavefunction = std::string{"wfn_copy"}}},
      .reference_weight = reference,
      .reset_interval   = reset_interval};
}

nda::array<ComplexType, 1> energy_series(std::string const& results)
{
  h5::file file(results, 'r');
  h5::group root(file);
  nda::array<ComplexType, 1> bins;
  h5::read(root, "Measurements/Stage0/Energy/bins", bins);
  return bins;
}

double max_abs_diff(nda::array<ComplexType, 1> const& a, nda::array<ComplexType, 1> const& b)
{
  REQUIRE(a.size() == b.size());
  double d = 0.0;
  for(long i = 0; i < a.size(); ++i) {
    d = std::max(d, std::abs(a(i) - b(i)));
  }
  return d;
}

} // namespace

/// Two identical systems: correlated sampling must propagate them identically. Without resets both systems run the
/// same arithmetic on the same numbers, so they stay bitwise equal for every reference weight. With first, system 0
/// branches on its own weights alone, as the standard run does, and stays bitwise equal to it. A reset recomputes
/// system 1's overlaps and local energies, which on several ranks can differ from system 0's propagated values by
/// rounding, and mean and max normalize the weights per system: these agree to rounding.
TEST_CASE("correlated sampling: identical systems", "[execute][correlated_sampling]")
{
  auto& mpi       = utils::make_unit_test_mpi_context();
  int const nwalk = 16 * mpi->comm.size();
  utils::TemporaryDirectory tmpdir;

  AFQMCParameters reference = stage_params(nwalk, std::nullopt);
  reference.output_name     = (tmpdir / "cs_reference").string();
  resolve_defaults(reference, *mpi);
  execute_simulation<HOST_MEMORY>(mpi, reference);

  struct Case
  {
    std::string name;
    CSReferenceWeight reference;
    int reset_interval;
  };
  std::vector<Case> const cases{
      {"first_no_reset", CSReferenceWeight::first, 0},
      {"first_reset", CSReferenceWeight::first, 10},
      {"mean_no_reset", CSReferenceWeight::mean, 0},
      {"mean_reset", CSReferenceWeight::mean, 10},
      {"max_reset", CSReferenceWeight::max, 10},
  };

  for(auto const& c: cases) {
    AFQMCParameters params = stage_params(nwalk, identical_system(c.reference, c.reset_interval));
    params.output_name     = (tmpdir / std::format("cs_{}", c.name)).string();
    resolve_defaults(params, *mpi);
    execute_simulation<HOST_MEMORY>(mpi, params);

    if(mpi->comm.root()) {
      INFO(c.name);
      auto const e_ref = energy_series(reference.output_name + ".results.h5");
      auto const e0    = energy_series(params.output_name + ".results.h5");
      auto const e1    = energy_series(params.output_name + "_cs1.results.h5");
      double const tol = 1e-10 * std::abs(e_ref(0));
      if(c.reset_interval == 0) {
        CHECK(max_abs_diff(e0, e1) == 0.0);
      } else {
        CHECK(max_abs_diff(e0, e1) < tol);
      }
      if(c.reference == CSReferenceWeight::first) {
        CHECK(max_abs_diff(e0, e_ref) == 0.0);
      } else {
        CHECK(max_abs_diff(e0, e_ref) < tol);
      }
    }
    mpi->comm.barrier();
  }
}

TEST_CASE("correlated sampling: input checks", "[parameter_defaults][correlated_sampling]")
{
  auto& mpi       = utils::make_unit_test_mpi_context();
  int const nwalk = 16 * mpi->comm.size();

  SECTION("valid input resolves")
  {
    AFQMCParameters params = stage_params(nwalk, identical_system(CSReferenceWeight::first, 10));
    CHECK_NOTHROW(resolve_defaults(params, *mpi));
  }

  SECTION("a correlated sampling block needs systems")
  {
    AFQMCParameters params = stage_params(nwalk, CorrelatedSamplingParameters{});
    CHECK_THROWS_AS(resolve_defaults(params, *mpi), AppAbortException);
  }

  SECTION("no bin may contain a reset: equilibration_steps a multiple of measure_interval")
  {
    AFQMCParameters params             = stage_params(nwalk, identical_system(CSReferenceWeight::first, 10));
    params.execute[0].measure_interval = 4;
    CHECK_THROWS_AS(resolve_defaults(params, *mpi), AppAbortException);
  }

  SECTION("no bin may contain a reset: reset_interval a multiple of measure_interval x binsize")
  {
    AFQMCParameters params    = stage_params(nwalk, identical_system(CSReferenceWeight::first, 10));
    params.execute[0].binsize = 3;
    CHECK_THROWS_AS(resolve_defaults(params, *mpi), AppAbortException);
  }

  SECTION("the stage measures the energy only")
  {
    AFQMCParameters params        = stage_params(nwalk, identical_system(CSReferenceWeight::mean, 0));
    params.execute[0].estimators.mixed = MixedEstimatorParameters{};
    CHECK_THROWS_AS(resolve_defaults(params, *mpi), AppAbortException);
  }

  SECTION("every system needs a wavefunction of its own name")
  {
    AFQMCParameters params = stage_params(nwalk, identical_system(CSReferenceWeight::first, 10));
    params.execute[0].correlated_sampling->systems[0].wavefunction = std::string{"wfn"};
    CHECK_THROWS_AS(resolve_defaults(params, *mpi), AppAbortException);
  }
}


namespace
{

/// Hand-set weights of two systems on nwalk walkers per rank. Walker g (global index) carries
/// w0 = 1 + 0.1 (g mod 7) and w1 = r_g w0 with a distinct ratio r_g = 2 + 0.01 g, which survives the population control
/// and so identifies the parent of every copy. On rank 0: walker 0 has weight only in system 1 (w0 = 0, w1 = 1.5),
/// walker 1 has none, and walker 2 is small in both systems (w0 = w1 = 1e-9).
struct RatioWeights
{
  int nglobal;
  nda::vector<ComplexType> w0, w1;
};

RatioWeights ratio_weights(int rank, int nranks, int nwalk)
{
  RatioWeights r{nranks * nwalk, nda::vector<ComplexType>(nwalk), nda::vector<ComplexType>(nwalk)};
  for(int i = 0; i < nwalk; ++i) {
    int const g = rank * nwalk + i;
    r.w0(i)     = 1.0 + 0.1 * (g % 7);
    r.w1(i)     = (2.0 + 0.01 * g) * r.w0(i);
  }
  if(rank == 0) {
    r.w0(0) = 0.0, r.w1(0) = 1.5;
    r.w0(1) = 0.0, r.w1(1) = 0.0;
    r.w0(2) = 1e-9, r.w1(2) = 1e-9;
  }
  return r;
}

double nearest_ratio(ComplexType ratio, int nglobal, double scale)
{
  double d = 1e300;
  for(int g = 3; g < nglobal; ++g) {
    d = std::min(d, std::abs(ratio - (2.0 + 0.01 * g) * scale));
  }
  return d;
}

} // namespace

/// Eq. 7 with weights that differ between the systems: every copy keeps its parent's ratio w1/w0 (first) or that
/// ratio times a_0/a_1 (mean, max), and with first every ordinary copy has |w0| = 1. Eq. 8: the walker with weight
/// only in system 1 survives exactly once, with w1 = 1.5 / w_safe; the walker without weight is removed; the walker
/// small in both systems is an ordinary comb candidate (not kept out of the comb). Eq. 9: the returned Q, computed by
/// hand from the weights before the comb, and Q = 0 for identical weights.
TEST_CASE("correlated sampling: population control keeps the weight ratios", "[correlated_sampling]")
{
  auto& mpi         = utils::make_unit_test_mpi_context();
  int const rank    = mpi->comm.rank();
  int const nranks  = mpi->comm.size();
  int const nwalk   = 12;
  Hamiltonian ham   = Hamiltonian::from_params(mpi, HamiltonianParameters{.name = "ham", .filename = ham_file()});
  WALKER_TYPES type = afqmc::getWalkerType(wfn_file());
  WalkerSetParameters const wlk_params{.name = "wset", .walker_type = type};
  WavefunctionParameters wfn_params{.name = "wfn", .filename = wfn_file()};
  apply_defaults(wfn_params, ham.getHamType());
  auto wfn = Wavefunction<HOST_MEMORY>::from_params(mpi, wfn_params, type, false, ham, nwalk);
  auto rng = std::make_shared<utils::RandomGenerator_t<>>(11);

  for(CSReferenceWeight reference: {CSReferenceWeight::first, CSReferenceWeight::mean, CSReferenceWeight::max}) {
    INFO(nlohmann::json(reference).get<std::string>());
    auto wset0 = WalkerSet<HOST_MEMORY>(mpi, rng, wlk_params, wfn.initial_guess(), nwalk);
    auto wset1 = WalkerSet<HOST_MEMORY>(mpi, rng, wlk_params, wfn.initial_guess(), nwalk);
    auto const w = ratio_weights(rank, nranks, nwalk);
    wset0.setProperty(WEIGHT, w.w0);
    wset1.setProperty(WEIGHT, w.w1);

    // averages a_m and, for first, w_safe = (sum of the reference weights of the walkers in the comb) / (N - 1)
    double a[2] = {0.0, 0.0};
    for(int i = 0; i < nwalk; ++i) {
      a[0] += std::abs(w.w0(i)), a[1] += std::abs(w.w1(i));
    }
    mpi->comm.all_reduce_in_place_n(a, 2, std::plus<>{});
    a[0] /= w.nglobal, a[1] /= w.nglobal;
    double comb_sum = 0.0;
    for(int i = 0; i < nwalk; ++i) {
      bool const special = (rank == 0 && i < 3);
      comb_sum += special ? 0.0 : std::abs(w.w0(i));
    }
    mpi->comm.all_reduce_in_place_n(&comb_sum, 1, std::plus<>{});
    comb_sum += a[0] * std::max(1e-9 / a[0], 1e-9 / a[1]); // the walker small in both systems
    double const wsafe = comb_sum / (w.nglobal - 1);

    // Eq. 9 on the normalized weights x_m = |w_m| / a_m: Q = (1/N) sum_n sqrt(2 (x_0^2 + x_1^2) / (x_0 + x_1)^2 - 1)
    double q_expected = 0.0;
    for(int i = 0; i < nwalk; ++i) {
      double const x0 = std::abs(w.w0(i)) / a[0], x1 = std::abs(w.w1(i)) / a[1];
      if(x0 + x1 > 0.0) {
        q_expected += std::sqrt(std::max(0.0, 2.0 * (x0 * x0 + x1 * x1) / ((x0 + x1) * (x0 + x1)) - 1.0));
      }
    }
    mpi->comm.all_reduce_in_place_n(&q_expected, 1, std::plus<>{});
    q_expected /= w.nglobal;

    CorrelatedSamplingParameters params{.reference_weight = reference, .safe_threshold = 1e-3};
    std::vector<WalkerSet<HOST_MEMORY>*> wsets{&wset0, &wset1};
    RealType const q = correlated_population_control(*mpi, *rng, wsets, params);
    CHECK(std::abs(q - q_expected) < 1e-12 * q_expected);
    REQUIRE(wset0.size() == nwalk);
    REQUIRE(wset1.size() == nwalk);

    nda::vector<ComplexType> v0(nwalk), v1(nwalk);
    wset0.getProperty(WEIGHT, v0);
    wset1.getProperty(WEIGHT, v1);
    int only_in_1 = 0, none = 0, small = 0;
    double scale = (reference == CSReferenceWeight::first) ? 1.0 : a[0] / a[1];
    for(int i = 0; i < nwalk; ++i) {
      if(v0(i) == 0.0) {
        none += (v1(i) == 0.0);
        if(v1(i) != 0.0) {
          ++only_in_1;
          if(reference == CSReferenceWeight::first) {
            CHECK(std::abs(v1(i) - 1.5 / wsafe) < 1e-12 * 1.5 / wsafe);
          }
        }
        continue;
      }
      small += (std::abs(v0(i)) < 1e-6);
      if(reference == CSReferenceWeight::first) {
        CHECK(std::abs(std::abs(v0(i)) - 1.0) < 1e-12);
      }
      CHECK(nearest_ratio(v1(i) / v0(i), w.nglobal, scale) < 1e-10 * scale);
    }
    none      = mpi->comm.all_reduce_value(none);
    only_in_1 = mpi->comm.all_reduce_value(only_in_1);
    small     = mpi->comm.all_reduce_value(small);
    CHECK(none == 0);
    CHECK(small == 0);
    if(reference == CSReferenceWeight::first) {
      CHECK(only_in_1 == 1);
    }
  }

  // identical weights in both systems: Q = 0
  {
    auto wset0   = WalkerSet<HOST_MEMORY>(mpi, rng, wlk_params, wfn.initial_guess(), nwalk);
    auto wset1   = WalkerSet<HOST_MEMORY>(mpi, rng, wlk_params, wfn.initial_guess(), nwalk);
    auto const w = ratio_weights(rank, nranks, nwalk);
    wset0.setProperty(WEIGHT, w.w0);
    wset1.setProperty(WEIGHT, w.w0);
    std::vector<WalkerSet<HOST_MEMORY>*> wsets{&wset0, &wset1};
    CorrelatedSamplingParameters params{.reference_weight = CSReferenceWeight::mean};
    CHECK(correlated_population_control(*mpi, *rng, wsets, params) == 0.0);
  }
}

/// A reset with different trial wavefunctions (BH, collinear walkers: the UHF determinant for system 0, a CASCI
/// expansion for system 1, so that the overlap ratios differ from 1): system 1 takes over the walkers of system 0 with
/// w1 = w0 |<T_1|phi>/<T_0|phi>| and its own local energy as pseudo energy.
TEST_CASE("correlated sampling: reset reweights to each system's trial", "[correlated_sampling]")
{
  auto& mpi             = utils::make_unit_test_mpi_context();
  int const nwalk       = 8;
  std::string const pre = utils::unit_test_base() + "BH/";
  Hamiltonian ham =
      Hamiltonian::from_params(mpi, HamiltonianParameters{.name = "ham", .filename = pre + "afqmc_H_rhf_collinear.h5"});
  WALKER_TYPES type = afqmc::getWalkerType(pre + "afqmc_uhf_nomsd.h5");
  WalkerSetParameters const wlk_params{.name = "wset", .walker_type = type};
  WavefunctionParameters p0{.name = "wfn0", .filename = pre + "afqmc_uhf_nomsd.h5"};
  WavefunctionParameters p1{.name = "wfn1", .filename = pre + "afqmc_casci_uhf_nomsd.h5"};
  apply_defaults(p0, ham.getHamType());
  apply_defaults(p1, ham.getHamType());
  auto wfn0 = Wavefunction<HOST_MEMORY>::from_params(mpi, p0, type, false, ham, nwalk);
  auto wfn1 = Wavefunction<HOST_MEMORY>::from_params(mpi, p1, type, false, ham, nwalk);
  auto rng      = std::make_shared<utils::RandomGenerator_t<>>(13);
  auto rng_prop = std::make_shared<utils::RandomGenerator_t<HOST_MEMORY>>(777);

  // spread the walkers apart, so that their overlap ratios differ
  auto wset0 = WalkerSet<HOST_MEMORY>(mpi, rng, wlk_params, wfn0.initial_guess(), nwalk);
  wfn0.runtime_optimization(wset0);
  PropagatorParameters prop_params{.name = "prop"};
  apply_defaults(prop_params, ham.getHamType());
  Propagator<HOST_MEMORY> prop{AFQMCBasePropagator<HOST_MEMORY>(prop_params, mpi, wfn0, rng_prop, 0.01)};
  for(int i = 0; i < 5; ++i) {
    prop.Propagate(wset0, 0.0);
  }
  prop.Orthogonalize(wset0);
  wfn0.Energy(wset0);
  nda::vector<ComplexType> w0(nwalk), lo0(nwalk);
  for(int i = 0; i < nwalk; ++i) {
    w0(i) = 0.5 + 0.25 * i;
  }
  wset0.setProperty(WEIGHT, w0);
  wset0.getProperty(OVLP, lo0);

  // reference values: system 0's walkers evaluated with system 1's trial
  auto check = wset0;
  wfn1.runtime_optimization(check);
  wfn1.Energy(check);
  nda::vector<ComplexType> lo1(nwalk), e1(nwalk), exx(nwalk), ej(nwalk);
  check.getProperty(OVLP, lo1);
  check.getProperty(E1_, e1);
  check.getProperty(EXX_, exx);
  check.getProperty(EJ_, ej);

  auto wset1 = wset0; // as the driver's setup: a copy of system 0's walkers, optimized for its own trial
  wfn1.runtime_optimization(wset1);
  std::vector<WalkerSet<HOST_MEMORY>*> wsets{&wset0, &wset1};
  std::vector<Wavefunction<HOST_MEMORY>*> wfns{&wfn0, &wfn1};
  reset_correlated_systems(wsets, wfns);

  nda::vector<ComplexType> w1(nwalk), eloc(nwalk);
  wset1.getProperty(WEIGHT, w1);
  wset1.getProperty(PSEUDO_ELOC_, eloc);
  double spread = 0.0;
  for(int i = 0; i < nwalk; ++i) {
    double const ratio = std::exp((lo1(i) - lo0(i)).real());
    spread             = std::max(spread, std::abs(ratio - 1.0));
    CHECK(std::abs(w1(i) - w0(i) * ratio) < 1e-12 * std::abs(w0(i) * ratio));
    ComplexType const el = e1(i) + exx(i) + ej(i);
    CHECK(std::abs(eloc(i) - el) < 1e-12 * std::abs(el));
  }
  CHECK(spread > 1e-6); // the two trials differ, so the reweighting is not trivially 1
}

} // namespace sfqmc
