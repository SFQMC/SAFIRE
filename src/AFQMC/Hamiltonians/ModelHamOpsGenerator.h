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

#include <string_view>
#include <vector>

#include "IO/app_loggers.h"
#include "utilities/mpi_context.h"

#include "AFQMC/config.h"
#include "AFQMC/parameters.hpp"

#include "AFQMC/HamiltonianOperations/HamiltonianOperations.h"

namespace sfqmc
{
namespace afqmc
{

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

// The interactions of a model Hamiltonian, see ModelHamOpsGenerator.icc. A hubbard_u component holds U1 in the upper
// half of its Uij and U2 in the lower half, if Uij has 2M rows.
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

// The energy matrices and HS fields of a model Hamiltonian; hij is its one-body term in the walker layout.
template<typename ValueType>
ModelTerms<ValueType> build_model_terms(WALKER_TYPES type, model_csr<ValueType> const& hij,
                                        std::vector<ModelInteraction<ValueType>> const& interactions);

template<MEMORY_SPACE MEM, bool REAL, typename ValueType>
SparseEnergy<MEM, REAL> make_sparse_energy(std::shared_ptr<utils::mpi_context_t<mpi3::communicator>> mpi,
                                           WALKER_TYPES type, ModelEnergyTerms<ValueType>&& terms, RealType E0);

// shift_1body puts the one-body terms of the fields (h0 and the mean-field shift) into the one-body propagator
// instead of vHS
template<MEMORY_SPACE MEM, bool REAL, typename ValueType>
ModelComponent<MEM, REAL> make_model_component(std::shared_ptr<utils::mpi_context_t<mpi3::communicator>> mpi,
                                               WALKER_TYPES type, ModelFieldTerms<ValueType>&& fields,
                                               bool shift_1body);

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

} // namespace afqmc
} // namespace sfqmc

#include "AFQMC/Hamiltonians/ModelHamOpsGenerator.icc"

