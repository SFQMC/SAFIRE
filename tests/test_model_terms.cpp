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

// Checks build_model_terms, which turns a model Hamiltonian into its energy matrices and HS fields, against the
// Hamiltonian written out in second quantization. The model has two sites with two bands each, so its 8
// spin-orbitals span a 256-state Fock space and every operator is a dense matrix on it.

#include "catch2/catch_test_macros.hpp"

#include "config.h"
#include "AFQMC/config.h"
#include "test_common.hpp"
#include "AFQMC/Hamiltonians/ModelHamOpsGenerator.h"
#include "numerics/sparse/sparse.hpp"

#include <array>
#include <bit>
#include <optional>
#include <random>
#include <string>
#include <utility>
#include <vector>

namespace sfqmc::afqmc
{

namespace
{

// two sites with two bands each, orbital i = 2 * site + band
constexpr long M = 4;
// spin-orbital a = sigma * M + i
constexpr long NSO = 2 * M;
constexpr unsigned DIM = 1u << NSO;

using FockMatrix = nda::array<ComplexType, 2>;
using FockVector = nda::array<ComplexType, 1>;

// c^dagger_a or c_a
struct Op {
  bool dagger;
  long a;
};
Op cdag(long a) { return {true, a}; }
Op c(long a) { return {false, a}; }

// The operator string ops applied right to left to the occupation-number state s: the Jordan-Wigner sign and the
// resulting state, or nothing if the string annihilates s.
std::optional<std::pair<RealType, unsigned>> apply_ops(std::vector<Op> const& ops, unsigned s) {
  RealType sign = 1.0;
  for(auto op = ops.rbegin(); op != ops.rend(); ++op) {
    unsigned const bit = 1u << op->a;
    if(((s & bit) != 0) == op->dagger) {
      return std::nullopt;
    }
    if(std::popcount(s & (bit - 1)) % 2 == 1) {
      sign = -sign;
    }
    s ^= bit;
  }
  return std::pair{sign, s};
}

FockMatrix zero_operator() { return nda::zeros<ComplexType>(DIM, DIM); }

// H += coeff * ops
void add_operator(FockMatrix& H, ComplexType coeff, std::vector<Op> const& ops) {
  for(unsigned s = 0; s < DIM; ++s) {
    if(auto r = apply_ops(ops, s)) {
      H(r->second, s) += r->first * coeff;
    }
  }
}

// prod_k (sum_a Phi(a, k) c^dagger_a) |0>
FockVector slater_state(nda::array<ComplexType, 2> const& Phi) {
  FockVector v = nda::zeros<ComplexType>(DIM);
  v(0) = 1.0;
  for(long k = 0; k < Phi.extent(1); ++k) {
    FockVector w = nda::zeros<ComplexType>(DIM);
    for(long a = 0; a < NSO; ++a) {
      for(unsigned s = 0; s < DIM; ++s) {
        if(auto r = apply_ops({cdag(a)}, s)) {
          w(r->second) += r->first * Phi(a, k) * v(s);
        }
      }
    }
    v = w;
  }
  return v;
}

// <psi| ops |phi> / <psi|phi>
ComplexType mixed(FockVector const& psi, std::vector<Op> const& ops, FockVector const& phi) {
  ComplexType num = 0.0;
  ComplexType den = 0.0;
  for(unsigned s = 0; s < DIM; ++s) {
    den += std::conj(psi(s)) * phi(s);
    if(auto r = apply_ops(ops, s)) {
      num += std::conj(psi(r->second)) * r->first * phi(s);
    }
  }
  return num / den;
}

// <psi| H |phi> / <psi|phi>
ComplexType mixed(FockVector const& psi, FockMatrix const& H, FockVector const& phi) {
  ComplexType num = 0.0;
  ComplexType den = 0.0;
  for(unsigned s = 0; s < DIM; ++s) {
    den += std::conj(psi(s)) * phi(s);
    for(unsigned t = 0; t < DIM; ++t) {
      num += std::conj(psi(s)) * H(s, t) * phi(t);
    }
  }
  return num / den;
}

// The couplings of the Hubbard-Kanamori Hamiltonian, eq-hk in docs/user_manual/hamiltonians.rst. U1, U2 and J are
// set for i < j only, which covers the on-site inter-band pairs (0,1), (2,3) and the inter-site pairs.
struct Couplings {
  nda::array<RealType, 1> U;
  nda::array<RealType, 2> U1;
  nda::array<RealType, 2> U2;
  nda::array<RealType, 2> J;
};

// Every coupling has a different magnitude, so a misplaced index shows; sU, sU1, sU2 and sJ are their signs.
Couplings make_couplings(RealType sU, RealType sU1, RealType sU2, RealType sJ) {
  Couplings k{nda::zeros<RealType>(M), nda::zeros<RealType>(M, M), nda::zeros<RealType>(M, M),
              nda::zeros<RealType>(M, M)};
  for(long i = 0; i < M; ++i) {
    k.U(i) = sU * (4.0 - 0.4 * i);
    for(long j = i + 1; j < M; ++j) {
      k.U1(i, j) = sU1 * (1.0 + 0.1 * i + 0.03 * j);
      k.U2(i, j) = sU2 * (0.7 + 0.1 * i + 0.03 * j);
      k.J(i, j) = sJ * (0.4 + 0.05 * i + 0.02 * j);
    }
  }
  return k;
}

// The interaction of eq-hk, term by term.
FockMatrix interaction_operator(Couplings const& k) {
  auto up = [](long i) { return i; };
  auto dn = [](long i) { return M + i; };
  FockMatrix H = zero_operator();
  for(long i = 0; i < M; ++i) {
    add_operator(H, k.U(i), {cdag(up(i)), c(up(i)), cdag(dn(i)), c(dn(i))});
    for(long j = i + 1; j < M; ++j) {
      add_operator(H, k.U1(i, j), {cdag(up(i)), c(up(i)), cdag(dn(j)), c(dn(j))});
      add_operator(H, k.U1(i, j), {cdag(dn(i)), c(dn(i)), cdag(up(j)), c(up(j))});
      add_operator(H, k.U2(i, j), {cdag(up(i)), c(up(i)), cdag(up(j)), c(up(j))});
      add_operator(H, k.U2(i, j), {cdag(dn(i)), c(dn(i)), cdag(dn(j)), c(dn(j))});
      add_operator(H, k.J(i, j), {cdag(up(i)), cdag(dn(j)), c(dn(i)), c(up(j))});
      add_operator(H, k.J(i, j), {cdag(up(i)), cdag(dn(i)), c(dn(j)), c(up(j))});
      add_operator(H, k.J(i, j), {cdag(up(j)), cdag(dn(i)), c(dn(j)), c(up(i))});
      add_operator(H, k.J(i, j), {cdag(up(j)), cdag(dn(j)), c(dn(i)), c(up(i))});
    }
  }
  return H;
}

// A random real symmetric one-body term on the spin-orbitals, without spin-flip terms for collinear walkers.
nda::array<RealType, 2> random_one_body(WALKER_TYPES type, std::mt19937& rng) {
  std::uniform_real_distribution<RealType> dist(-1.0, 1.0);
  nda::array<RealType, 2> h = nda::zeros<RealType>(NSO, NSO);
  for(long a = 0; a < NSO; ++a) {
    for(long b = a; b < NSO; ++b) {
      if(type == COLLINEAR && a / M != b / M) {
        continue;
      }
      h(a, b) = dist(rng);
      h(b, a) = h(a, b);
    }
  }
  return h;
}

// A random Slater determinant of 3 + 2 electrons, with definite spin for collinear walkers.
nda::array<ComplexType, 2> random_determinant(WALKER_TYPES type, std::mt19937& rng) {
  long const nup = 3;
  long const ndn = 2;
  std::uniform_real_distribution<RealType> dist(-1.0, 1.0);
  nda::array<ComplexType, 2> Phi = nda::zeros<ComplexType>(NSO, nup + ndn);
  for(long k = 0; k < nup + ndn; ++k) {
    for(long a = 0; a < NSO; ++a) {
      if(type == NONCOLLINEAR || (k < nup) == (a < M)) {
        Phi(a, k) = ComplexType{dist(rng), dist(rng)};
      }
    }
  }
  return Phi;
}

template<typename ValueType>
model_csr<ValueType> to_model_csr(nda::array<RealType, 2> const& A) {
  nda::array<ValueType, 2> B(A);
  return math::sparse::to_csr<HOST_MEMORY, int, int>(B);
}

// h in the walker layout: (2M, M) with the spin blocks stacked for collinear walkers, (2M, 2M) for noncollinear ones
template<typename ValueType>
model_csr<ValueType> walker_one_body(WALKER_TYPES type, nda::array<RealType, 2> const& h) {
  if(type == NONCOLLINEAR) {
    return to_model_csr<ValueType>(h);
  }
  nda::array<RealType, 2> hij(NSO, M);
  for(long s = 0; s < 2; ++s) {
    auto block = nda::range(s * M, (s + 1) * M);
    hij(block, nda::range::all) = h(block, block);
  }
  return to_model_csr<ValueType>(hij);
}

// A hubbard_u component carrying some of the on-site U, U1 and U2 terms, or a hubbard_j component; share is the
// fraction of their couplings it carries.
struct Component {
  PropagatorTypes hst;
  bool onsite = false;
  bool U1 = false;
  bool U2 = false;
  bool J = false;
  RealType share = 1.0;
};

// the interactions of comp: J, or U1 (on-site U on the diagonal, U1 above it) and U2
template<typename ValueType>
std::vector<ModelInteraction<ValueType>> make_interactions(Component const& comp, Couplings const& k) {
  if(comp.J) {
    nda::array<RealType, 2> Jij = comp.share * k.J;
    return {{to_model_csr<ValueType>(Jij), comp.hst, ModelInteractionKind::J}};
  }
  nda::array<RealType, 2> U1 = nda::zeros<RealType>(M, M);
  nda::array<RealType, 2> U2 = nda::zeros<RealType>(M, M);
  for(long i = 0; i < M; ++i) {
    if(comp.onsite) {
      U1(i, i) = comp.share * k.U(i);
    }
    for(long j = i + 1; j < M; ++j) {
      if(comp.U1) {
        U1(i, j) = comp.share * k.U1(i, j);
      }
      if(comp.U2) {
        U2(i, j) = comp.share * k.U2(i, j);
      }
    }
  }
  return {{to_model_csr<ValueType>(U1), comp.hst, ModelInteractionKind::U1},
          {to_model_csr<ValueType>(U2), comp.hst, ModelInteractionKind::U2}};
}

// The spin-orbitals (a, b) of the pair index IJ of the propagation index set: (sigma * M + i) * M + j in the
// collinear (nspin, M, M) layout, a * 2M + b in the noncollinear one.
std::pair<long, long> propagation_pair(WALKER_TYPES type, long IJ) {
  if(type == COLLINEAR) {
    long const a = IJ / M;
    return {a, (a / M) * M + IJ % M};
  }
  return {IJ / NSO, IJ % NSO};
}

// sum over fields of 1/2 v_n^2 + h0, the interaction the HS fields decouple
template<typename ValueType>
FockMatrix hs_operator(ModelTerms<ValueType> const& terms, WALKER_TYPES type) {
  FockMatrix H = zero_operator();
  long const nIJ = terms.n2IJ.size();
  for(auto const& fields : terms.fields) {
    for(long k = 0; k < nIJ; ++k) {
      auto const [a, b] = propagation_pair(type, terms.n2IJ(k));
      add_operator(H, fields.h0(k), {cdag(a), c(b)});
    }
    auto const Vn = math::sparse::to_array<'N'>(fields.VnT);
    for(long n = 0; n < Vn.extent(0); ++n) {
      for(long k = 0; k < nIJ; ++k) {
        for(long l = 0; l < nIJ; ++l) {
          if(Vn(n, k) == 0.0 || Vn(n, l) == 0.0) {
            continue;
          }
          auto const [a, b] = propagation_pair(type, terms.n2IJ(k));
          auto const [p, q] = propagation_pair(type, terms.n2IJ(l));
          add_operator(H, 0.5 * Vn(n, k) * Vn(n, l), {cdag(a), c(b), cdag(p), c(q)});
        }
      }
    }
  }
  return H;
}

// E1 and the two-body energy of the energy matrices for G(a, b) = <c^dagger_a c_b>, contracted as SparseEnergy and
// ModelHamOps do: g^T VJ g + g^T VX g per spin, and g_dn^T VJ[2] g_up across spins for collinear walkers. The
// energy index set is i * M + j in both collinear spin blocks.
template<typename ValueType>
nda::array<ComplexType, 1> wick_energy(ModelTerms<ValueType> const& terms, WALKER_TYPES type,
                                       nda::array<ComplexType, 2> const& G) {
  auto const& e = terms.energy;
  long const nIJ = terms.n2IJ_energy.size();
  long const nspin = type == COLLINEAR ? 2 : 1;
  nda::array<ComplexType, 2> g(nspin, nIJ);
  for(long s = 0; s < nspin; ++s) {
    for(long n = 0; n < nIJ; ++n) {
      long const IJ = terms.n2IJ_energy(n);
      if(type == COLLINEAR) {
        g(s, n) = G(s * M + IJ / M, s * M + IJ % M);
      } else {
        g(s, n) = G(IJ / NSO, IJ % NSO);
      }
    }
  }
  auto bilinear = [&](model_csr<ValueType> const& V, long s, long t) {
    auto const A = math::sparse::to_array<'N'>(V);
    ComplexType sum = 0.0;
    for(long m = 0; m < nIJ; ++m) {
      for(long n = 0; n < nIJ; ++n) {
        sum += g(s, m) * A(m, n) * g(t, n);
      }
    }
    return sum;
  };

  ComplexType E1 = 0.0;
  ComplexType E2 = 0.0;
  for(long s = 0; s < nspin; ++s) {
    auto const h = math::sparse::to_array<'N'>(e.hij[s]);
    for(long n = 0; n < nIJ; ++n) {
      E1 += h(0, n) * g(s, n);
    }
    E2 += bilinear(e.VJ[s], s, s) + bilinear(e.VX[s], s, s);
  }
  if(type == COLLINEAR) {
    E2 += bilinear(e.VJ[2], 1, 0);
  }
  return {E1, E2};
}

template<typename ValueType>
void check_model_terms(std::vector<Component> const& components, Couplings const& k, WALKER_TYPES type) {
  std::mt19937 rng(7);
  auto const h = random_one_body(type, rng);
  std::vector<ModelInteraction<ValueType>> interactions;
  for(auto const& comp : components) {
    for(auto& interaction : make_interactions<ValueType>(comp, k)) {
      interactions.push_back(std::move(interaction));
    }
  }
  auto const terms = build_model_terms(type, walker_one_body<ValueType>(type, h), interactions);

  FockMatrix H1 = zero_operator();
  for(long a = 0; a < NSO; ++a) {
    for(long b = 0; b < NSO; ++b) {
      add_operator(H1, h(a, b), {cdag(a), c(b)});
    }
  }
  FockMatrix const H2 = interaction_operator(k);

  // the HS fields reproduce the interaction exactly, whatever the signs of the couplings
  CHECK_THAT(hs_operator(terms, type), utils::Approx(H2, 1e-10, 1e-10));

  // the energy matrices give the mixed estimator of two different determinants
  auto const psi = slater_state(random_determinant(type, rng));
  auto const phi = slater_state(random_determinant(type, rng));
  nda::array<ComplexType, 2> G(NSO, NSO);
  for(long a = 0; a < NSO; ++a) {
    for(long b = 0; b < NSO; ++b) {
      G(a, b) = mixed(psi, {cdag(a), c(b)}, phi);
    }
  }
  nda::array<ComplexType, 1> const E_ref{mixed(psi, H1, phi), mixed(psi, H2, phi)};
  CHECK_THAT(wick_energy(terms, type, G), utils::Approx(E_ref, 1e-10, 1e-10));
}

} // namespace

TEST_CASE("model_terms: two-site two-band Hubbard-Kanamori", "[model_hamiltonian]")
{
  std::array<char const*, 4> const hst_names{"continuous_charge", "continuous_spin", "discrete_charge",
                                             "discrete_spin"};

  struct Case {
    std::string name;
    std::vector<Component> components;
    // signs of on-site U, U1, U2 and J
    std::array<RealType, 4> signs;
  };
  std::vector<Case> cases;
  for(auto hu : all_propagator_types) {
    for(auto hj : {ContinuousChargePropagator, ContinuousSpinPropagator}) {
      cases.push_back({std::string("U, U1, U2 ") + hst_names[hu] + ", J " + hst_names[hj],
                       {{.hst = hu, .onsite = true, .U1 = true, .U2 = true}, {.hst = hj, .J = true}},
                       {1.0, 1.0, 1.0, 1.0}});
    }
  }
  // U1 split over two components of the same HS type, U2 alone in a component, and both signs at once
  cases.push_back({"mixed components and signs",
                   {{.hst = DiscreteSpinPropagator, .onsite = true},
                    {.hst = ContinuousChargePropagator, .U1 = true, .share = 0.5},
                    {.hst = ContinuousChargePropagator, .U1 = true, .share = 0.5},
                    {.hst = DiscreteChargePropagator, .U2 = true},
                    {.hst = ContinuousSpinPropagator, .J = true}},
                   {1.0, 1.0, -1.0, -1.0}});

  for(auto const& cs : cases) {
    for(RealType sign : {1.0, -1.0}) {
      auto const k = make_couplings(sign * cs.signs[0], sign * cs.signs[1], sign * cs.signs[2], sign * cs.signs[3]);
      for(auto type : {COLLINEAR, NONCOLLINEAR}) {
        INFO(cs.name << ", interaction sign " << sign << ", " << (type == COLLINEAR ? "collinear" : "noncollinear"));
        check_model_terms<RealType>(cs.components, k, type);
        check_model_terms<ComplexType>(cs.components, k, type);
      }
    }
  }
}

} // namespace sfqmc::afqmc
