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

#pragma once

#include <algorithm>
#include <array>
#include <map>
#include <string_view>
#include <tuple>
#include <vector>

#include "IO/app_loggers.h"
#include "utilities/check_shape.hpp"
#include "utilities/mpi_context.h"

#include "AFQMC/config.h"
#include "AFQMC/parameters.hpp"

#include "AFQMC/HamiltonianOperations/HamiltonianOperations.h"

namespace sfqmc::afqmc {

template<typename T>
using model_csr = math::sparse::csr_matrix<T, HOST_MEMORY, int, int>;

// The model_type of a ModelComponent of the Hamiltonian file.
enum class ModelType { one_body, hubbard_u, hubbard_j };

// the ModelType of a lowercase model_type name
inline ModelType to_model_type(std::string_view name) {
  if(name == "one_body") {
    return ModelType::one_body;
  }
  if(name == "hubbard_u") {
    return ModelType::hubbard_u;
  }
  utils::check(name == "hubbard_j", "Unknown model_type: {}", name);
  return ModelType::hubbard_j;
}

// Orbitals are walker spin-orbitals a = σM + i (σ = 0 up, 1 down) and ρ_ab = c†_a c_b. A model Hamiltonian is
// h + Σ w ρ_ab ρ_cd, where the products come from the M x M interactions
//   U1: U1(i,i) n_i↑ n_i↓ and U1(i,j) (n_i↑ n_j↓ + n_i↓ n_j↑) for i < j,
//   U2: U2(i,j) (n_i↑ n_j↑ + n_i↓ n_j↓) for i < j,
//   J:  J(i,j) (ρ_i↑j↑ + ρ_j↑i↑)(ρ_i↓j↓ + ρ_j↓i↓) for i < j.
// A hubbard_u component holds U1 in the upper half of its Uij and U2 in the lower half, if Uij has 2M rows.
// Couplings with |w| < coupling_cutoff are dropped once the interactions are summed (see make_model_csr).
enum class ModelInteractionKind { U1, U2, J };

// An M x M interaction of the model Hamiltonian, with the HS transformation it is decoupled by.
template<typename ValueType>
struct ModelInteraction {
  model_csr<ValueType> matrix;
  PropagatorTypes hst;
  ModelInteractionKind kind;
};

// What SparseEnergy is built from: the one-body rows hij and the direct (VJ) and exchange (VX) matrices over the
// energy index pairs.
template<typename ValueType>
struct ModelEnergyTerms {
  std::vector<model_csr<ValueType>> hij;
  std::vector<model_csr<ValueType>> VJ;
  std::vector<model_csr<ValueType>> VX;
};

// The fields of one HS transformation: VnT(field, n) and the one-body counterterm h0(n) over the index pairs of the
// fields. U1 and U2 are the interactions the discrete transformations take their prefactors from, empty for
// continuous ones.
template<typename ValueType>
struct ModelFieldTerms {
  PropagatorTypes ptype;
  model_csr<ComplexType> VnT;
  nda::array<ComplexType, 1> h0;
  model_csr<ValueType> U1;
  model_csr<ValueType> U2;
};

template<typename ValueType>
struct ModelTerms {
  // the index pair encodings (see build_index_pair_encoding) of the energy, over the Green's function of one spin,
  // and of the fields, over that of all spins
  nda::array<long, 1> n2IJ_energy;
  nda::array<long, 1> n2IJ;
  ModelEnergyTerms<ValueType> energy;
  // one entry per HS transformation that has fields, in PropagatorTypes order
  std::vector<ModelFieldTerms<ValueType>> fields;
};

namespace detail {

template<typename T>
using model_entry = std::tuple<int, int, T>;

inline constexpr RealType coupling_cutoff = 1e-6;

// f(r, c, value) for every stored entry of A, row by row
void for_each_model_entry(auto const& A, auto&& f) {
  auto vals = A.values();
  auto cols = A.columns();
  for(int r = 0; r < A.extent(0); ++r) {
    for(long p = A.row_begin(r); p < A.row_end(r); ++p) {
      f(r, cols(p), vals(p));
    }
  }
}

// Entries at the same position are summed in order, and sums below coupling_cutoff dropped.
template<typename T>
model_csr<T> make_model_csr(int nrows, int ncols, std::vector<model_entry<T>> const& entries) {
  std::map<std::array<int, 2>, T> sums;
  for(auto const& [r, c, v] : entries) {
    sums[{r, c}] += v;
  }
  nda::vector<long> nnzpr = nda::zeros<long>(nrows);
  for(auto const& [rc, v] : sums) {
    ++nnzpr(rc[0]);
  }
  model_csr<T> A({nrows, ncols}, nnzpr);
  for(auto const& [rc, v] : sums) {
    if(std::abs(v) >= coupling_cutoff) {
      A.emplace_back(rc, v);
    }
  }
  A.remove_empty_spaces();
  return A;
}

// An HS field v = sqrt(s w) (A + s B), with A and B the sums of ρ_ab over the listed pairs and s = 1 (-1) for a charge
// (spin) transformation. ½ v² = w A B + (s w / 2) Σ n_a + R, the sum running over the pairs (a, b) of A and B. h0
// cancels the one-body part. R vanishes for the density fields of U, and is -s w (n_i↑ n_j↑ + n_i↓ n_j↓) for the
// field of J(i,j).
template<typename ValueType>
struct HSField {
  ValueType w;
  std::vector<std::array<int, 2>> A;
  std::vector<std::array<int, 2>> B;
};

} // namespace detail

// The index pair encoding n2IJ of a set of elements (r, c) of a Green's function with ncols columns: their flat
// positions r * ncols + c, sorted and without repeats. n2IJ(n) is the n-th of the index pairs ModelHamOps gathers
// from G and scatters into the one-body propagator.
inline nda::array<long, 1> build_index_pair_encoding(int ncols, std::vector<std::array<int, 2>> const& pairs) {
  std::vector<long> IJ;
  IJ.reserve(pairs.size());
  for(auto [r, c] : pairs) {
    IJ.push_back(long(r) * ncols + c);
  }
  std::ranges::sort(IJ);
  auto const last = std::ranges::unique(IJ).begin();
  nda::array<long, 1> n2IJ(last - IJ.begin());
  std::copy(IJ.begin(), last, n2IJ.data());
  return n2IJ;
}

// the n with n2IJ(n) = r * ncols + c
inline int IJ2n(nda::array<long, 1> const& n2IJ, int ncols, std::array<int, 2> rc) {
  auto const [r, c] = rc;
  return std::lower_bound(n2IJ.data(), n2IJ.data() + n2IJ.size(), long(r) * ncols + c) - n2IJ.data();
}

// The terms of the mixed estimate of the energy, over the energy index pairs, which are returned with them. With
// g_s(n) = G_IJ = <c†_I c_J> for the n-th pair (I, J) in the spin block s of G, SparseEnergy evaluates
//   E1  = E0 + Σ_s hij_s · g_s,
//   EJ  = Σ_s g_s^T VJ_s g_s + g_1^T VJ_2 g_0,
//   EXX = Σ_s g_s^T VX_s g_s,
// with s = 0 (up), 1 (down) for COLLINEAR walkers. For NONCOLLINEAR walkers the one block is all of G, and there
// is only s = 0. Wick's theorem gives <ρ_ab ρ_cd> = G_ab G_cd - G_ad G_cb, as b != c in every product, so
// w ρ_ab ρ_cd adds w to VJ(ab, cd) and -w to VX(ad, cb). For COLLINEAR walkers, the exchange term needs a and c of
// the same spin s and goes to VX_s, with the direct term to VJ_s. Otherwise the direct term goes to VJ_2, with the
// down pair as row.
template<typename ValueType>
std::pair<nda::array<long, 1>, ModelEnergyTerms<ValueType>>
model_energy_terms(WALKER_TYPES type, model_csr<ValueType> const& hij, model_csr<ValueType> const& U1,
                   model_csr<ValueType> const& U2, model_csr<ValueType> const& J) {
  using namespace detail;
  bool const collinear = type == COLLINEAR;
  int const M = hij.extent(0) / 2;
  int const M2 = collinear ? M : 2 * M;
  utils::check_shape(hij, "hij", 2 * M, M2);
  auto spin = [&](int a) { return a / M; };
  // the index of a in its spin block of G, a itself for NONCOLLINEAR walkers
  auto orbital = [&](int a) { return a % M2; };
  auto has_exchange = [&](int a, int c) { return !collinear || spin(a) == spin(c); };

  std::vector<std::tuple<ValueType, int, int, int, int>> products;
  for_each_model_entry(U1, [&](int i, int j, ValueType w) {
    products.emplace_back(w, i, i, M + j, M + j);
    if(i != j) {
      products.emplace_back(w, M + i, M + i, j, j);
    }
  });
  for_each_model_entry(U2, [&](int i, int j, ValueType w) {
    products.emplace_back(w, i, i, j, j);
    products.emplace_back(w, M + i, M + i, M + j, M + j);
  });
  for_each_model_entry(J, [&](int i, int j, ValueType w) {
    products.emplace_back(w, i, j, M + i, M + j);
    products.emplace_back(w, i, j, M + j, M + i);
    products.emplace_back(w, j, i, M + i, M + j);
    products.emplace_back(w, j, i, M + j, M + i);
  });

  std::vector<std::array<int, 2>> pairs;
  for_each_model_entry(hij, [&](int r, int c, ValueType) { pairs.push_back({orbital(r), orbital(c)}); });
  for(auto const& [w, a, b, c, d] : products) {
    pairs.push_back({orbital(a), orbital(b)});
    pairs.push_back({orbital(c), orbital(d)});
    if(has_exchange(a, c)) {
      pairs.push_back({orbital(a), orbital(d)});
      pairs.push_back({orbital(c), orbital(b)});
    }
  }
  auto n2IJ = build_index_pair_encoding(M2, pairs);
  int const nIJ = n2IJ.size();
  auto n = [&](int a, int b) { return IJ2n(n2IJ, M2, {orbital(a), orbital(b)}); };

  std::vector<std::vector<model_entry<ValueType>>> VJ(collinear ? 3 : 1), VX(collinear ? 2 : 1);
  for(auto const& [w, a, b, c, d] : products) {
    if(has_exchange(a, c)) {
      int const s = collinear ? spin(a) : 0;
      VJ[s].emplace_back(n(a, b), n(c, d), w);
      VX[s].emplace_back(n(a, d), n(c, b), -w);
    } else if(spin(a) == 1) {
      VJ[2].emplace_back(n(a, b), n(c, d), w);
    } else {
      VJ[2].emplace_back(n(c, d), n(a, b), w);
    }
  }
  auto to_csr = [&](auto const& blocks) {
    std::vector<model_csr<ValueType>> m;
    for(auto const& entries : blocks) {
      m.push_back(make_model_csr(nIJ, nIJ, entries));
    }
    return m;
  };

  // hij as dense rows over the index set, one per spin for collinear walkers
  int const nspin = collinear ? 2 : 1;
  nda::array<ValueType, 2> h = nda::zeros<ValueType>(nspin, nIJ);
  for_each_model_entry(hij, [&](int r, int c, ValueType v) { h(collinear ? spin(r) : 0, n(r, c)) = v; });
  std::vector<model_csr<ValueType>> hij_rows;
  for(int s = 0; s < nspin; ++s) {
    model_csr<ValueType> row({1, nIJ}, nIJ);
    for(int k = 0; k < nIJ; ++k) {
      row.emplace_back({0, k}, h(s, k));
    }
    hij_rows.push_back(std::move(row));
  }

  ModelEnergyTerms<ValueType> terms{std::move(hij_rows), to_csr(VJ), to_csr(VX)};
  return {std::move(n2IJ), std::move(terms)};
}

// The energy matrices and HS fields of a model Hamiltonian; hij is its one-body term in the walker layout, (2M, M) for
// COLLINEAR and (2M, 2M) for NONCOLLINEAR walkers (see the sparse broadcast_one_body).
template<typename ValueType>
ModelTerms<ValueType> build_model_terms(WALKER_TYPES type, model_csr<ValueType> const& hij,
                                        std::vector<ModelInteraction<ValueType>> const& interactions) {
  using namespace detail;
  utils::check(type == COLLINEAR || type == NONCOLLINEAR, "Model Hamiltonians need COLLINEAR or NONCOLLINEAR walkers.");
  bool const collinear = type == COLLINEAR;
  int const M = hij.extent(0) / 2;

  // the entries of U1, U2 and J (in ModelInteractionKind order) per HS transformation
  std::array<char const*, 3> const kind_names{"U1", "U2", "J"};
  std::array<std::array<std::vector<model_entry<ValueType>>, all_propagator_types.size()>, kind_names.size()> entries;
  for(auto const& [m, hst, kind] : interactions) {
    utils::check_shape(m, "interaction", M, M);
    utils::check(kind != ModelInteractionKind::J || is_continuous(hst),
                 "Hubbard J needs a continuous HS transformation.");
    int const k = static_cast<int>(kind);
    // only U1 has diagonal terms
    bool const diagonal = kind == ModelInteractionKind::U1;
    // MAM: ignoring lower diagonal terms seems to confuse users, consider reading everything
    //      and just transposing the terms here
    for_each_model_entry(m, [&](int i, int j, ValueType w) {
      if(i < j || (diagonal && i == j)) {
        entries[k][hst].emplace_back(i, j, w);
      } else {
        app_warning("Ignoring {}({}, {}) = {}: only entries with i {} j are used", kind_names[k], i, j, w,
                    diagonal ? "<=" : "<");
      }
    });
  }
  auto& [u1_entries, u2_entries, j_entries] = entries;

  auto summed = [&](auto const& buckets) {
    std::vector<model_entry<ValueType>> all;
    for(auto const& entries : buckets) {
      all.insert(all.end(), entries.begin(), entries.end());
    }
    return make_model_csr(M, M, all);
  };
  ModelTerms<ValueType> terms;
  std::tie(terms.n2IJ_energy, terms.energy) =
      model_energy_terms(type, hij, summed(u1_entries), summed(u2_entries), summed(j_entries));

  std::array<model_csr<ValueType>, all_propagator_types.size()> U1, U2, J;
  for(auto hst : all_propagator_types) {
    J[hst] = make_model_csr(M, M, j_entries[hst]);
  }
  // the remainder R of the J fields (see HSField) is cancelled by same-spin terms s J(i,j) in the continuous charge
  // transformation
  for_each_model_entry(J[ContinuousChargePropagator], [&](int i, int j, ValueType w) {
    u2_entries[ContinuousChargePropagator].emplace_back(i, j, w);
  });
  for_each_model_entry(J[ContinuousSpinPropagator], [&](int i, int j, ValueType w) {
    u2_entries[ContinuousChargePropagator].emplace_back(i, j, -w);
  });

  std::array<std::vector<HSField<ValueType>>, all_propagator_types.size()> fields;
  for(auto hst : all_propagator_types) {
    U1[hst] = make_model_csr(M, M, u1_entries[hst]);
    U2[hst] = make_model_csr(M, M, u2_entries[hst]);
    for_each_model_entry(U1[hst], [&](int i, int j, ValueType w) {
      fields[hst].push_back({w, {{i, i}}, {{M + j, M + j}}});
      if(i != j) {
        fields[hst].push_back({w, {{M + i, M + i}}, {{j, j}}});
      }
    });
    for_each_model_entry(U2[hst], [&](int i, int j, ValueType w) {
      fields[hst].push_back({w, {{i, i}}, {{j, j}}});
      fields[hst].push_back({w, {{M + i, M + i}}, {{M + j, M + j}}});
    });
    for_each_model_entry(J[hst], [&](int i, int j, ValueType w) {
      fields[hst].push_back({w, {{i, j}, {j, i}}, {{M + i, M + j}, {M + j, M + i}}});
    });
  }

  // The fields act on the Green's function of all spins at once, whose collinear spin blocks are stacked as rows:
  // the pairs keep the spin of their row.
  int const M2 = collinear ? M : 2 * M;
  auto in_G = [&](int a, int b) { return std::array{a, b % M2}; };
  std::vector<std::array<int, 2>> pairs;
  for(auto const& bucket : fields) {
    for(auto const& [w, A, B] : bucket) {
      for(auto const& field_pairs : {A, B}) {
        for(auto [a, b] : field_pairs) {
          pairs.insert(pairs.end(), {in_G(a, b), in_G(a, a)});
        }
      }
    }
  }
  terms.n2IJ = build_index_pair_encoding(M2, pairs);
  int const nIJ = terms.n2IJ.size();
  auto n = [&](int a, int b) { return IJ2n(terms.n2IJ, M2, in_G(a, b)); };

  for(auto hst : all_propagator_types) {
    if(fields[hst].empty()) {
      continue;
    }
    RealType const sign = is_charge(hst) ? 1.0 : -1.0;

    // 4 entries per field, as in the VnT Discrete_GeneralUJ rebuilds and copies values() from
    int const nfields = fields[hst].size();
    model_csr<ComplexType> VnT({nfields, nIJ}, 4);
    nda::array<ComplexType, 1> h0 = nda::zeros<ComplexType>(nIJ);
    for(int f = 0; f < nfields; ++f) {
      auto const& [w, A, B] = fields[hst][f];
      ComplexType const root = std::sqrt(ComplexType(sign * w));
      for(auto [a, b] : A) {
        VnT.add({f, n(a, b)}, root);
        h0(n(a, a)) += -0.5 * sign * w;
      }
      for(auto [a, b] : B) {
        VnT.add({f, n(a, b)}, sign * root);
        h0(n(a, a)) += -0.5 * sign * w;
      }
    }
    VnT.remove_empty_spaces();

    ModelFieldTerms<ValueType> bucket{hst, std::move(VnT), std::move(h0), {}, {}};
    if(is_discrete(hst)) {
      bucket.U1 = std::move(U1[hst]);
      bucket.U2 = std::move(U2[hst]);
    }
    terms.fields.push_back(std::move(bucket));
  }
  return terms;
}

namespace detail {

template<MEMORY_SPACE MEM, bool REAL, typename ValueType>
SparseEnergy<MEM, REAL> make_sparse_energy(std::shared_ptr<utils::mpi_context_t<mpi3::communicator>> mpi,
                                           WALKER_TYPES type, ModelEnergyTerms<ValueType>&& terms, RealType E0) {
  if constexpr(MEM == HOST_MEMORY) {
    return SparseEnergy<MEM, REAL>(mpi, type, std::move(terms.hij), std::move(terms.VJ), std::move(terms.VX), E0);
  } else {
    using csrM_dev = math::sparse::csr_matrix<ValueType, MEM, int, int>;
    auto to_device = [](std::vector<model_csr<ValueType>> const& host) {
      std::vector<csrM_dev> dev;
      dev.reserve(host.size());
      for(auto const& m : host) {
        dev.emplace_back(m);
      }
      return dev;
    };
    return SparseEnergy<MEM, REAL>(mpi, type, to_device(terms.hij), to_device(terms.VJ), to_device(terms.VX), E0);
  }
}

// shift_1body puts the one-body terms of the fields (h0 and the mean-field shift) into the one-body propagator
// instead of vHS
template<MEMORY_SPACE MEM, bool REAL, typename ValueType>
ModelComponent<MEM, REAL> make_model_component(std::shared_ptr<utils::mpi_context_t<mpi3::communicator>> mpi,
                                               WALKER_TYPES type, ModelFieldTerms<ValueType>&& fields,
                                               bool shift_1body) {
  nda::array<ComplexType, 2> Vn_array = math::sparse::to_array<'T'>(fields.VnT);
  auto SpVn = math::sparse::to_csr<HOST_MEMORY, int, int>(Vn_array);

  auto h0_dev = memory::share_from_root(*mpi, [&] { return memory::to_memory_space<MEM>(std::move(fields.h0)); });

  if(is_continuous(fields.ptype)) {
    return ModelComponent<MEM, REAL>(Continuous_GeneralUJ<MEM>(mpi, type, fields.ptype, std::move(h0_dev), SpVn,
                                                               fields.VnT, shift_1body));
  }
  return ModelComponent<MEM, REAL>(Discrete_GeneralUJ<MEM, REAL>(mpi, type, fields.ptype, std::move(h0_dev), SpVn,
                                                                 fields.VnT, fields.U1, fields.U2, shift_1body));
}

} // namespace detail

// The ModelHamOps of the model terms, with the trial determinants PsiC(det, spin, orbital, electron) and the
// constant energy E0. shift_1body puts the one-body terms of the fields into the one-body propagator.
template<MEMORY_SPACE MEM, bool REAL, typename ValueType>
ModelHamOps<MEM, REAL> make_model_ham_ops(std::shared_ptr<utils::mpi_context_t<mpi3::communicator>> mpi,
                                          WALKER_TYPES type, int nel_up, int nel_dn,
                                          memory::const_shared_array<MEM, ComplexType, 4> PsiC,
                                          ModelTerms<ValueType> terms, RealType E0, bool shift_1body) {
  auto ET = detail::make_sparse_energy<MEM, REAL>(mpi, type, std::move(terms.energy), E0);
  std::vector<ModelComponent<MEM, REAL>> Hams;
  Hams.reserve(terms.fields.size());
  for(auto& fields : terms.fields) {
    Hams.emplace_back(detail::make_model_component<MEM, REAL>(mpi, type, std::move(fields), shift_1body));
  }
  return ModelHamOps<MEM, REAL>(mpi, type, nel_up, nel_dn, std::move(PsiC), std::move(ET),
                                std::move(terms.n2IJ_energy), std::move(Hams), std::move(terms.n2IJ));
}

class ModelHamOpsGenerator
{
public:
  ModelHamOpsGenerator(const HamiltonianParameters& params)
      : fileName(params.filename), shift_1body(params.shift_1body)
  {}

  HamiltonianType getHamType() const { return HamiltonianType::model_hamiltonian; }

  template<MEMORY_SPACE MEM>
  HamiltonianOperations<MEM> getHamiltonianOperations(WALKER_TYPES type,
                 std::shared_ptr<utils::mpi_context_t<mpi3::communicator>> mpi,
                 nda::array<PsiT_Matrix<MEM>,2> const& PsiT);

protected:

  std::string fileName = "";
  bool shift_1body = false;

  template<MEMORY_SPACE MEM, bool REAL>
  HamiltonianOperations<MEM> getHamiltonianOperations_impl(WALKER_TYPES type,
                 std::shared_ptr<utils::mpi_context_t<mpi3::communicator>> mpi,
                 nda::array<PsiT_Matrix<MEM>,2> const& PsiT);

};

} // namespace sfqmc::afqmc
