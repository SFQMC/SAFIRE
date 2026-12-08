#pragma once

#include <string>
#include <string_view>
#include <vector>
#include <optional>
#include <variant>
#include <filesystem>

#include "AFQMC/config.h"
#include "AFQMC/Walkers/WalkerConfig.hpp"
#include "utilities/json.hpp"
#include "numerics/shared_array/const_shared_array.hpp"


namespace sfqmc::afqmc {

enum class DriverType {
  afqmc,
  ftafqmc,
};
SAFIRE_DEFINE_ENUM_NAMES(DriverType, afqmc, ftafqmc);

SAFIRE_DEFINE_ENUM(WALKER_TYPES, {
  {UNDEFINED_WALKER_TYPE, "undefined"},
  {CLOSED, "closed"},
  {COLLINEAR, "collinear"},
  {NONCOLLINEAR, "noncollinear"},
});

  
enum class PHMSDEnergyAlgorithm {
  reference, // loop over unique configurations, calculate G and evaluate E from scratch
  woodbury, // use ph_reference_energy and ph_excited_energy, which requires compact R matrix
  // fapbq, // not implemented yet
};
SAFIRE_DEFINE_ENUM_NAMES(PHMSDEnergyAlgorithm, reference, woodbury);

struct WavefunctionParameters {
  std::string name{};
  std::string filename{}; // required

  int ndets_to_read{-1};
  // the two optionals below depend on the hamiltonian type, so resolve_defaults fills them in
  std::optional<PHMSDEnergyAlgorithm> algorithm{};
  std::optional<bool> dense_trial{};
  int nwalk_block_size{8};
  int ndet_block_size{4096};

  // system
};
SAFIRE_DEFINE_PARAMETERS(WavefunctionParameters, name, filename, ndets_to_read, algorithm, dense_trial,
                         nwalk_block_size, ndet_block_size);

/// Every walker starts out as the initial guess of this wavefunction.
struct WavefunctionSource {
  utils::BlockRef<WavefunctionParameters> wavefunction{};
};
SAFIRE_DEFINE_PARAMETERS(WavefunctionSource, wavefunction);

/// What a walker set is initialized from. In the input it is an object whose single key names
/// the kind of source, e.g. {"wavefunction": "rhf"}.
using WalkerSetSourceParameters = std::variant<WavefunctionSource>;

template<utils::detail::basic_json SafireJson>
void to_json(SafireJson& j, const WalkerSetSourceParameters& source) {
  std::visit([&j](const auto& alternative) { j = alternative; }, source);
}

inline void from_json(const nlohmann::json& j, WalkerSetSourceParameters& source) {
  utils::check(j.is_object() && j.size() == 1,
               "A walker set source has to be an object with exactly one of the keys {{\"wavefunction\"}}, but "
               "found {}.", j.dump());
  if(j.contains("wavefunction")) {
    source = j.get<WavefunctionSource>();
  } else {
    utils::check(false, "Unknown walker set source \"{}\", it has to be one of {{\"wavefunction\"}}.",
                 j.items().begin().key());
  }
}

struct WalkerSetParameters {
  // an unnamed block cannot be referenced, so it is registered under a generated name
  std::string name{};
  // resolve_defaults falls back to the least general walker type that every hamiltonian and
  // wavefunction of the input can be used with, the same one for every walker set
  std::optional<WALKER_TYPES> walker_type{};

  // resolve_defaults falls back to the wavefunction of the execute block that introduces the walker set
  std::optional<WalkerSetSourceParameters> from{};
};
SAFIRE_DEFINE_PARAMETERS(WalkerSetParameters, name, walker_type, from);

// Precision of the Cholesky tensors of dense factorized hamiltonians. fp64 stores them in double.
// The others store them in single precision and differ in how the GPU contracts them: plain fp32,
// TF32 tensor cores, or TF32 tensor cores in three passes for about fp32 accuracy.
enum class MixedPrecision {
  fp64,
  fp32,
  tf32,
  tf32x3,
};
SAFIRE_DEFINE_ENUM(MixedPrecision, {
  {MixedPrecision::fp64, "fp64"},
  {MixedPrecision::fp32, "fp32"},
  {MixedPrecision::tf32, "tf32"},
  {MixedPrecision::tf32x3, "3xtf32"},
});

struct HamiltonianParameters {
  std::string name{};
  std::string filename{};
  int max_memory{2000}; // MiB
  bool shift_1body{};
  int buffer_size{4096};
  MixedPrecision mixed_precision{MixedPrecision::fp64};
};
SAFIRE_DEFINE_PARAMETERS(HamiltonianParameters, name, filename, max_memory, shift_1body, buffer_size,
                         mixed_precision);

struct PropagatorParameters {
  std::string name{};

  // The optionals below default to 50.0, 10.0, 1.0, true, except for a ModelHamiltonian,
  // where they default to 100.0, 50.0, 50.0, false. resolve_defaults fills them in.
  int taylor_n{6};
  std::optional<double> vbias_bound{};
  std::optional<double> upper_cutoff_scale{};
  std::optional<double> lower_cutoff_scale{};
  // No walker may carry more than max(weight_bound_floor, weight_bound_fraction*N), where N
  // is the global target population, i.e. the total weight the population is rescaled to.
  double weight_bound_floor{100.0};
  double weight_bound_fraction{0.1};
  bool subtractMF{true};
  bool hybrid{true};
  bool printP1eigval{false};
  bool free_projection{false};
  // Unset: the propagator times dense and sparse 1-body propagators and keeps the faster
  std::optional<bool> denseP1{};
  std::optional<bool> denseP2{};
  bool debug_verbosity{false};
  bool natural_shift{true};
  bool use_cp_constraint{false};
  bool project_force_bias{false};
};
SAFIRE_DEFINE_PARAMETERS(PropagatorParameters, name, taylor_n, vbias_bound, upper_cutoff_scale,
                         lower_cutoff_scale, weight_bound_floor, weight_bound_fraction,
                         subtractMF, hybrid,
                         printP1eigval, free_projection, denseP1, denseP2, debug_verbosity, natural_shift,
                         use_cp_constraint, project_force_bias);

struct H5PathParameters {
  std::string filename{};
  std::string group{"/"};

  template<MEMORY_SPACE MEM, typename T, int Rank>
  memory::const_shared_array<MEM, T, Rank> load_shared(utils::mpi_context_t<boost::mpi3::communicator>& mpi, std::string const& dataset) const {
    return memory::share_from_root(mpi, [&dataset, this] {
      h5::file f(filename, 'r');
      h5::group root(f);
      h5::group g = root.open_group(group);

      nda::array<T, Rank> result;
      h5::read(g, dataset, result);
      return memory::to_memory_space<MEM>(result);
    });
  }
};
SAFIRE_DEFINE_PARAMETERS(H5PathParameters, filename, group);

struct OneRDMParameters {
  std::optional<H5PathParameters> rotation{};
};
SAFIRE_DEFINE_PARAMETERS(OneRDMParameters, rotation);

struct DiagonalTwoRDMParameters {
};
SAFIRE_DEFINE_EMPTY_PARAMETERS(DiagonalTwoRDMParameters);

struct TwoRDMParameters {
};
SAFIRE_DEFINE_EMPTY_PARAMETERS(TwoRDMParameters);

/// `pairs` points at an h5 group whose datasets each define one orbital pair map. Every
/// dataset in the group becomes a correlator, named after the dataset.
struct PairCorrParameters {
  H5PathParameters pairs{};
};
SAFIRE_DEFINE_PARAMETERS(PairCorrParameters, pairs);

struct SpinCorrParameters {
};
SAFIRE_DEFINE_EMPTY_PARAMETERS(SpinCorrParameters);

struct EnergyEstimatorParameters {
  // the estimator may use a different wavefunction and hamiltonian than the driver
  std::optional<std::string> wavefunction{};
  std::optional<std::string> hamiltonian{};

  // in units of steps. resolve_defaults falls back to the measure_interval of the enclosing
  // execute block
  std::optional<int> measure_interval{};
};
SAFIRE_DEFINE_PARAMETERS(EnergyEstimatorParameters, wavefunction, hamiltonian, measure_interval);

struct MixedEstimatorParameters {
  std::optional<std::string> wavefunction{};
  std::optional<std::string> hamiltonian{};

  // in units of steps. resolve_defaults falls back to the measure_interval of the enclosing
  // execute block
  std::optional<int> measure_interval{};

  // observables: an observable is measured if and only if its block is present in the input,
  // so one that takes no parameters is requested by an empty block, e.g. "twordm": {}
  std::optional<OneRDMParameters> onerdm{};
  std::optional<DiagonalTwoRDMParameters> diag_twordm{};
  std::optional<TwoRDMParameters> twordm{};
  std::optional<PairCorrParameters> paircorr{};
  std::optional<SpinCorrParameters> spincorr{};
};
SAFIRE_DEFINE_PARAMETERS(MixedEstimatorParameters, wavefunction, hamiltonian, measure_interval,
                         onerdm, diag_twordm, twordm, paircorr, spincorr);

struct BackPropEstimatorParameters {
  std::optional<std::string> wavefunction{};
  std::optional<std::string> hamiltonian{};

  // the back propagation lengths, in steps. Required.
  std::optional<std::vector<int>> propagation_steps{};

  // in units of steps. if not set fall back to the walker_ortho_interval of the
  // enclosing execute block, which is the interval the forward propagation orthogonalizes at.
  // Only "backprop" retraces the propagation and uses this; "time_evolved_bp" ignores it
  std::optional<int> walker_ortho_interval{};
  bool path_restoration{true};
  bool extra_path_restoration{false};

  // observables: an observable is measured if and only if its block is present in the input,
  // so one that takes no parameters is requested by an empty block, e.g. "twordm": {}
  std::optional<OneRDMParameters> onerdm{};
  std::optional<DiagonalTwoRDMParameters> diag_twordm{};
  std::optional<TwoRDMParameters> twordm{};
  std::optional<PairCorrParameters> paircorr{};
  std::optional<SpinCorrParameters> spincorr{};
};
SAFIRE_DEFINE_PARAMETERS(BackPropEstimatorParameters, wavefunction, hamiltonian, propagation_steps,
                         walker_ortho_interval, path_restoration, extra_path_restoration, onerdm, diag_twordm,
                         twordm, paircorr, spincorr);

struct EstimatorParameters {
  // the energy is measured unless the input removes it with "energy": null
  std::optional<EnergyEstimatorParameters> energy{EnergyEstimatorParameters{}};
  std::optional<MixedEstimatorParameters> mixed{};

  // only one bp estimator may be defined at once
  std::optional<BackPropEstimatorParameters> backprop{};
  std::optional<BackPropEstimatorParameters> time_evolved_bp{};
};
SAFIRE_DEFINE_PARAMETERS(EstimatorParameters, energy, mixed, backprop, time_evolved_bp);

/// Reads a parameter whose default resolve_defaults is responsible for filling in.
template<typename T>
const T& resolved(const std::optional<T>& value, std::string_view name) {
  utils::check(value.has_value(), "The parameter '{}' was not resolved. Did resolve_defaults run?", name);
  return *value;
}

/// Reference weight on which the shared branching decision of a correlated sampling stage is taken
/// (Chen, Yang, Morales, Zhang, PRR 5, 043169 (2023), Eq. 6): the mean or the maximum of the
/// walker's weights in all systems, each system normalized by its average weight, or the weight in
/// the first system (the stage's own hamiltonian). For `first`, a walker whose weight in the first
/// system is at most safe_threshold times that system's average weight but which carries weight in
/// another system is not branched (Eq. 8); otherwise its weight in the other systems would be lost.
enum class CSReferenceWeight {
  mean,
  max,
  first,
};
SAFIRE_DEFINE_ENUM_NAMES(CSReferenceWeight, mean, max, first);

/// One additional system of a correlated sampling stage. The wavefunction has to have a name of
/// its own, since a wavefunction is built for, and cached with, one hamiltonian.
struct CorrelatedSystemParameters {
  std::optional<utils::BlockRef<HamiltonianParameters>> hamiltonian{}; // required
  std::optional<utils::BlockRef<WavefunctionParameters>> wavefunction{}; // required
};
SAFIRE_DEFINE_PARAMETERS(CorrelatedSystemParameters, hamiltonian, wavefunction);

/// Correlated sampling with correlated branching and population control: the stage's own
/// system and the systems listed here are propagated side by side with identical auxiliary
/// field random numbers, and one population control decision, taken on a reference weight,
/// is applied to all of them, each walker keeping its weight ratio to the reference weight
/// (Chen et al., PRR 5, 043169 (2023), Eq. 7). The results of system m, the stage's own being
/// system 0, go to the stage group Stage<N>_cs<m> of the results file.
struct CorrelatedSamplingParameters {
  std::vector<CorrelatedSystemParameters> systems{};
  CSReferenceWeight reference_weight{CSReferenceWeight::mean};
  // dynamic reset (Chen et al., Fig. 4): after equilibration, every reset_interval steps (after that step's
  // measurement) the systems m >= 1 restart from the walkers of system 0, reweighted to their own trial
  // wavefunctions. 0 = never.
  int reset_interval{0};
  // reference_weight first: threshold w_th of Eq. 8, relative to the average weight of the first system
  double safe_threshold{1e-3};
};
SAFIRE_DEFINE_PARAMETERS(CorrelatedSamplingParameters, systems, reference_weight, reset_interval, safe_threshold);

struct ExecuteParameters {
  std::optional<utils::BlockRef<WalkerSetParameters>> walker_set{};
  std::optional<utils::BlockRef<WavefunctionParameters>> wavefunction{}; // required
  std::optional<utils::BlockRef<HamiltonianParameters>> hamiltonian{};
  std::optional<utils::BlockRef<PropagatorParameters>> propagator{};
  EstimatorParameters estimators{};

  std::optional<int> steps{}; // required
  int equilibration_steps{100};
  int binsize{1}; // number of measurements averaged into one bin of the results file
  int sweeps{1}; // finite temperature sweeps
  int population_control_interval{DEFAULT_POPULATION_CONTROL_INTERVAL};
  int walker_ortho_interval{DEFAULT_WALKER_ORTHO_INTERVAL};

  // the fallback measurement interval of every estimator that does not bring one of its own.
  // In steps for the ground state driver, in sweeps for the finite temperature one, where a
  // sweep is one sample; resolve_defaults picks the default accordingly
  std::optional<int> measure_interval{};
  bool print_sweep_step{false}; // ftafqmc only

  std::optional<double> timestep{}; // required
  // required: the total number of walkers over all ranks, split so that the walker counts of two
  // ranks differ by at most one
  std::optional<int> num_walkers{};

  // fraction of the gap to the average energy that Eshift closes, once per step of the
  // equilibration phase; defaults to decaying within a tenth of that phase
  std::optional<double> Eshift_relaxation_factor{};
  std::optional<double> initial_Eshift{};

  // ground state driver only: propagate further systems correlated with this one
  std::optional<CorrelatedSamplingParameters> correlated_sampling{};
};
SAFIRE_DEFINE_PARAMETERS(ExecuteParameters, walker_set, wavefunction, hamiltonian, propagator, estimators, steps,
                         equilibration_steps, binsize, sweeps, population_control_interval,
                         walker_ortho_interval, measure_interval, print_sweep_step,
                         timestep, num_walkers, Eshift_relaxation_factor, initial_Eshift, correlated_sampling);


struct AFQMCParameters {
  // selects which driver runs the execute blocks
  DriverType driver{DriverType::afqmc};

  // results will be written to `<output_name>.results.h5`. defaults to the name of the input file
  // without its extension. Unlike every other path in the input, it is relative to the directory
  // AFQMC was launched from rather than to the input file
  std::string output_name{};

  // seeds the random number generators of the whole run, every stage included. Without one
  // resolve_defaults draws one, so a run can always be reproduced from the printed parameters
  std::optional<int> seed{};

  std::vector<ExecuteParameters> execute{};

  // blocks declared outside of an execute block have to be named, so that an execute block can refer to them
  std::vector<WalkerSetParameters> walker_sets{};
  std::vector<WavefunctionParameters> wavefunctions{};
  std::vector<HamiltonianParameters> hamiltonians{};
  std::vector<PropagatorParameters> propagators{};
};
SAFIRE_DEFINE_PARAMETERS(AFQMCParameters, driver, output_name, seed, execute, walker_sets, wavefunctions,
                         hamiltonians, propagators);


/// Parses the input json file. An input that does not name its output is named after the input file itself.
AFQMCParameters parse_input_file(const std::filesystem::path &filename);
void print_parameters(const AFQMCParameters& params);

}
