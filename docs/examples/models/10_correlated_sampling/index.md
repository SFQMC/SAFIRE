---
jupytext:
  text_representation:
    extension: .md
    format_name: myst
    format_version: 0.13
    jupytext_version: 1.19.1
kernelspec:
  display_name: Python 3 (ipykernel)
  language: ipython3
  name: python3
---

# Correlated Sampling: an Energy Derivative of the Hubbard Model

In this tutorial we compute the double occupancy of the half-filled Hubbard model,

$$
D = \Big\langle \sum_i \hat n_{i\uparrow} \hat n_{i\downarrow} \Big\rangle = \frac{dE_0}{dU}
\approx \frac{E_0(U+\delta U) - E_0(U-\delta U)}{2\,\delta U},
$$

as the finite difference of two ground-state energies. Computed in two independent AFQMC runs, the difference of the
energies carries the statistical errors of both runs, so the error of $D$ grows as $1/\delta U$. Correlated sampling
propagates the two Hamiltonians side by side with the same auxiliary-field random numbers and one shared branching and
population control decision, so that most of the noise cancels in the difference [1]. The error of $D$ then becomes
nearly independent of $\delta U$, and $\delta U$ can be taken small enough that the finite difference is exact.

We reproduce the 4×4 example of Ref. [1] (Sec. IV A, Figs. 5 and 6): the square lattice with periodic boundary
conditions, $U = 4$, half filling. Exact diagonalization gives $D = 1.84201$.

[1] S. Chen, Y. Yang, M. A. Morales, and S. Zhang, _Algorithm for branching and population control in correlated
sampling_, Phys. Rev. Research **5**, 043169 (2023). DOI: https://doi.org/10.1103/PhysRevResearch.5.043169

```{code-cell} ipython3
import os
# This is in case you have a GPU-enabled JAX but are running on CPU.
os.environ['JAX_PLATFORMS'] = 'cpu'

from jax import config
config.update("jax_enable_x64", True)

import matplotlib.pyplot as plt
import numpy as np

# create scratch directory in notebook path
%mkdir -p {_dh[0]}/data
%cd -q {_dh[0]}/data
```

## Lattice and Hamiltonians

The two systems are the Hubbard model at $U \pm \delta U$. Correlated sampling shares the random numbers of the
auxiliary fields, so the fields themselves should change smoothly with the Hamiltonian: with a continuous
Hubbard-Stratonovich transformation the propagated fields of the two systems differ by an amount proportional to
$\delta U$. (With the default discrete fields, a shared random number picks different discrete field values in the two
systems at a rate proportional to $\delta U$, and every such event decorrelates the walker.)

```{code-cell} ipython3
from safiretools import Lattice, LatticeHamiltonian

U, dU = 4.0, 0.01
D_exact = 1.84201  # exact diagonalization, 4x4, U = 4, half filling

lattice = Lattice.from_type('square', (4, 4), boundaries=('periodic', 'periodic'), twists=(0.0, 0.0))
N = lattice.N_sites
nelec = (N // 2, N // 2)

def hubbard(U):
    return LatticeHamiltonian.from_lattice(lattice, t=1.0, U=U, hst_types={"U": "continuous_spin"})

ham_lo, ham_hi = hubbard(U - dU), hubbard(U + dU)
```

## Trial Wavefunction

Both systems use the same trial wavefunction, a generalized Hartree-Fock (GHF) determinant of the Hubbard model at an
effective interaction $U_\text{eff} = 1.5$, obtained with AutoHF. Its antiferromagnetic moments can point in any
direction at the same Hartree-Fock energy, but the phaseless constraint with a spin decomposition along $z$ is not
invariant under spin rotations. As in the half-filling example (and Ref. [2]), we rotate the moments into the $x$-$y$
plane; a trial with moments along $z$ gives a much poorer mixed estimate, and with it a longer relaxation after every
reset.

[2] M. Qin, H. Shi, and S. Zhang, Phys. Rev. B **94**, 085103 (2016). DOI: https://doi.org/10.1103/PhysRevB.94.085103

```{code-cell} ipython3
from autohf import solve_hf, AutoHFHamiltonian
from safiretools import Wavefunction

hf_settings = dict(
    steps=2000,
    opt_method="lbfgs",
    ansatz="SD_ROT",
    nelec=nelec,
    batch_size=8,
    seed=1,
    noncollinear=True,
)
hf = solve_hf(hamiltonian=AutoHFHamiltonian(hubbard(1.5)), settings=hf_settings)
orbitals = np.asarray(hf[0]["orbitals"][0]).reshape(2, N, -1)   # (spin, site, electron)

def moments(orb):
    """Local moments (m_x, m_y, m_z) of a determinant with spin-orbitals orb[spin, site, electron]."""
    q, _ = np.linalg.qr(orb.reshape(2 * N, -1))
    P = (q @ q.conj().T).reshape(2, N, 2, N)       # P[s, i, t, j] = <c^+_{jt} c_{is}>
    up, dn, ud = np.diagonal(P[0, :, 0]).real, np.diagonal(P[1, :, 1]).real, np.diagonal(P[0, :, 1])
    return np.stack([ud.real, -ud.imag, 0.5 * (up - dn)], axis=1)

print("moments along z before the rotation:", np.abs(moments(orbitals)[:, 2]).mean())
# rotate every spin by 90 degrees about y: moments along z turn into moments along x
R = np.array([[1.0, -1.0], [1.0, 1.0]]) / np.sqrt(2.0)
orbitals = np.einsum("st,tie->sie", R, orbitals)
print("moments along z after the rotation: ", np.abs(moments(orbitals)[:, 2]).mean())
trial = Wavefunction.from_single_determinant(orbitals)
```

## Correlated Sampling Input

The stage's own Hamiltonian and wavefunction are system 0 ($U - \delta U$); the `correlated_sampling` block adds system
1 ($U + \delta U$). Every system needs a wavefunction block of its own name, even when it reads the same trial.

The calculation follows the dynamic scheme of Ref. [1] (Fig. 4). The correlation between the systems decays during the
random walk, so every `reset_interval` steps after equilibration system 1 restarts from the walkers of system 0. After
each reset the energy difference starts at the mixed estimate of $\partial H/\partial U$ in the walker distribution of
system 0, and relaxes to its ground-state value within an imaginary time of order one; that part of every reset window is
discarded in the analysis. Late in a window the weights of the two systems drift apart, and occasionally a window loses
its correlation altogether, so we reset every $\tau = 4.4$.

The shared branching decision is taken on a reference weight. The two systems here differ only by $\delta U = 0.01$, so
we branch on the weights of system 0 (`"first"`); for systems that differ appreciably, `"mean"` keeps both populations
balanced.

```{code-cell} ipython3
from safiretools import write_jobfile

timestep = 0.01
reset_interval = 440       # tau = 4.4 between resets
n_windows = 20
equilibration_steps = 1000

common = {
    "timestep": timestep,
    "steps": equilibration_steps + n_windows * reset_interval,
    "equilibration_steps": equilibration_steps,
    "num_walkers": 640,
    "population_control_interval": 5,
    "measure_interval": 1,
}

write_jobfile(
    "afqmc_cs.json",
    {
        "seed": 42,
        "execute": {
            "wavefunction": {"name": "trial_lo", "filename": trial},
            "hamiltonian": {"name": "ham_lo", "filename": ham_lo},
            **common,
            "correlated_sampling": {
                "reference_weight": "first",
                "reset_interval": reset_interval,
                "systems": [
                    {
                        "hamiltonian": {"name": "ham_hi", "filename": ham_hi},
                        "wavefunction": {"name": "trial_hi", "filename": trial},
                    }
                ],
            },
        },
    },
)
```

```{code-cell} ipython3
:tags: [scroll-output]

!mpirun -n 16 $AFQMC_EXEC afqmc_cs.json
```

The log shows the energy of system 0, the difference $E_1 - E_0$, and the correlation metric $Q$ of Ref. [1] (Eq. 9),
which is zero while the two systems carry identical walker weights and grows as they drift apart. Both systems write to
`afqmc_cs.results.h5`: system 0 to the stage `Stage0_cs0`, system 1 to `Stage0_cs1`.

## Analysis

The energy is measured at every step. We cut both energy series into the reset windows (window 0 follows the
equilibration without a reset and is left out), form the finite difference step by step, and average over the windows at
equal imaginary time since the reset.

```{code-cell} ipython3
from safiretools import Results

results = Results("afqmc_cs.results.h5", stage="") # stage="" reads all stages at once with prefix
E_lo = results.timeseries("Stage0_cs0/Energy").real
E_hi = results.timeseries("Stage0_cs1/Energy").real
D_steps = (E_hi - E_lo) / (2 * dU)

windows = D_steps[: n_windows * reset_interval].reshape(n_windows, reset_interval)[1:]
tau = (np.arange(reset_interval) + 1) * timestep

plt.plot(tau, windows.mean(axis=0), label="correlated sampling")
plt.fill_between(tau, windows.mean(axis=0) - windows.std(axis=0, ddof=1) / np.sqrt(len(windows)),
                 windows.mean(axis=0) + windows.std(axis=0, ddof=1) / np.sqrt(len(windows)), alpha=0.3)
plt.axhline(D_exact, color="k", lw=0.8, label="exact")
plt.ylim(1.75, 2.25)
plt.xlabel(r"imaginary time since the reset $\tau$")
plt.ylabel(r"$(E_{U+\delta U} - E_{U-\delta U}) / 2\delta U$")
plt.legend()
plt.show()
```

The first steps after every reset show the relaxation from the mixed estimate. Following Ref. [1], we discard
$\tau < 1.2$ of every window and take the window averages as independent samples.

```{code-cell} ipython3
discard = int(round(1.2 / timestep))
D_windows = windows[:, discard:].mean(axis=1)
D_cs, D_cs_err = D_windows.mean(), D_windows.std(ddof=1) / np.sqrt(len(D_windows))
print(f"correlated sampling: D = {D_cs:.4f} +- {D_cs_err:.4f}   (exact {D_exact})")
```

## Comparison: Two Independent Runs

For comparison, we compute the same finite difference from two independent runs at $U \pm \delta U$ with the same
settings, which together cost the same as the correlated run.

```{code-cell} ipython3
for name, ham in (("lo", ham_lo), ("hi", ham_hi)):
    write_jobfile(
        f"afqmc_{name}.json",
        {"seed": 7 if name == "lo" else 8,
         "execute": {"wavefunction": trial, "hamiltonian": ham, **common}},
    )
```

```{code-cell} ipython3
:tags: [scroll-output]

!mpirun -n 16 $AFQMC_EXEC afqmc_lo.json
!mpirun -n 16 $AFQMC_EXEC afqmc_hi.json
```

```{code-cell} ipython3
skip = equilibration_steps  # the stored series starts after equilibration; drop as much again
E_lo_ind, err_lo = Results("afqmc_lo.results.h5").average("Energy", skip=skip)
E_hi_ind, err_hi = Results("afqmc_hi.results.h5").average("Energy", skip=skip)
D_ind = (E_hi_ind.real - E_lo_ind.real) / (2 * dU)
D_ind_err = np.hypot(err_lo.real, err_hi.real) / (2 * dU)
print(f"independent runs:    D = {D_ind:.3f} +- {D_ind_err:.3f}")
print(f"correlated sampling: D = {D_cs:.4f} +- {D_cs_err:.4f}")
print(f"variance reduction at equal cost: {(D_ind_err / D_cs_err) ** 2:.0f}")
```

With these short runs the correlated estimate agrees with the exact value within its statistical error of about
$2 \times 10^{-3}$, while the independent runs at the same cost cannot resolve $D$ at this $\delta U$. The error of
correlated sampling is nearly independent of $\delta U$ down to $\delta U = 10^{-10}$ (Fig. 6 of Ref. [1]); more
walkers, and longer or more reset windows, reduce it further.

## For Further Thinking

* Repeat the calculation with `dU = 1e-5` or `dU = 0.5`. How do the error and the finite-difference bias change?
* Change `reference_weight` to `"mean"` or `"max"`, or make the two systems more different (larger `dU`). With `"first"`
  only system 0's weights steer the branching; how do the correlation metric $Q$ in the log and the error of the
  energy difference change?
* Skip the rotation of the trial into the $x$-$y$ plane. How do the relaxation after a reset and the error change?
* How long after a reset does the energy difference take to relax, and how does that depend on $U_\text{eff}$ of the
  trial?
