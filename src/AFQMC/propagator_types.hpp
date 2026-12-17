#pragma once

// Split out of AFQMC/config.h so a device kernel body can name PropagatorTypes without compiling
// the whole AFQMC configuration under nvcc.

#include <array>
#include <string_view>

namespace sfqmc
{
namespace afqmc
{

/* Remember to propagate any changes to this enum to the device Kernel
   routines for construct_X_Model */
enum PropagatorTypes
{
  ContinuousChargePropagator,
  ContinuousSpinPropagator,
  DiscreteChargePropagator,
  DiscreteSpinPropagator,
  UndefinedPropagator
};

// the defined HS transformations, in PropagatorTypes order
inline constexpr std::array all_propagator_types{ContinuousChargePropagator, ContinuousSpinPropagator,
                                                 DiscreteChargePropagator, DiscreteSpinPropagator};

constexpr bool is_continuous(PropagatorTypes p) {
  return p == ContinuousChargePropagator || p == ContinuousSpinPropagator;
}

constexpr bool is_discrete(PropagatorTypes p) {
  return p == DiscreteChargePropagator || p == DiscreteSpinPropagator;
}

// a charge transformation decouples into densities n_a + n_b, a spin one into n_a - n_b
constexpr bool is_charge(PropagatorTypes p) {
  return p == ContinuousChargePropagator || p == DiscreteChargePropagator;
}

// the lowercase hst_type name of p
constexpr std::string_view propagator_type_name(PropagatorTypes p) {
  constexpr std::array<std::string_view, 5> names{"continuous_charge", "continuous_spin", "discrete_charge",
                                                  "discrete_spin", "undefined"};
  return names[p];
}

// the PropagatorTypes of a lowercase hst_type name, UndefinedPropagator for an unknown one
constexpr PropagatorTypes to_propagator_type(std::string_view name) {
  for(auto p : all_propagator_types) {
    if(propagator_type_name(p) == name) {
      return p;
    }
  }
  return UndefinedPropagator;
}

} // namespace afqmc
} // namespace sfqmc
