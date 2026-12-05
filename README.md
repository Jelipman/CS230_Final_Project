Code for the CS230 final report *Evidence of Physical Understanding in Neural Network–Based Combustion Chemistry
Models: Toward Trustworthy Surrogates for CFD* (Josh Lipman, Stanford University, 2026).

Description of contents: 

| File | Description |
|---|---|
| `nn_model.py` | Shared NN code including initializations, forward propagation, Huber penalty, saving and loading |
| `h2_ignition_delay.py` | Hydrogen ignition-delay NNs A and C, test errors, attribution agreement, explosion-limit agreement |
| `ch4_relaxation.py` | Methane one-step NN including relaxation output and the Sobolev-type loss |
| `ch4_finetune.py` | Fine-tuning methane NNs to a sampled variant of FFCM-2 |
| `data/` | All hydrogen data of the report and a subset of the methane data |
| `weights/` | Example trained NNs in the report |

## Setup

```bash
python -m pip install -r requirements.txt
```

## Evaluate the trained NNs of the report

```bash
python h2_ignition_delay.py --evaluate
python ch4_relaxation.py --evaluate
python ch4_finetune.py --evaluate
```

## Training

```bash
python h2_ignition_delay.py             # NNs A and C
python ch4_relaxation.py --epochs 300   # Methane network on the 20,000 states in data/
python ch4_finetune.py --epochs 40      # Fine-tune the nominal network to posterior sample 4
```

## Data

`data/h2_ignition.npz` has all hydrogen data. The 10 input columns are T (K), log10(P / atm) and log10 of the mole fractions
of H2, O2, H2O, H, O, OH, HO2 and H2O2. The labels are log10 of the time to ignition in seconds.

| Arrays | Content |
|---|---|
| `X_traj`, `y_traj` | 60,000 states along 3000 ignition trajectories |
| `X_pert`, `y_pert` | 11,434 perturbed states |
| `X_test_traj`, `y_test_traj` | 6000 held-out trajectory states |
| `X_test_pert`, `y_test_pert` | 862 held-out perturbed states |
| `map0_*`, `map1_*` | Attribution data along the two held-out ignition trajectories. `X0` is the states, `Xp` is the same states with each of 8 species multiplied by 1.25, and `S` is the exact sensitivities |
| `grid_*` | Data on 5 radicals used to create the explosion-limit map in a grid of 31 initial temperatures and 21 pressures |

`data/ch4_states.npz` has 20,000 of the 1.33 million methane training states, sampled at random. Labels come from the 37-species skeletal FFCM-2.

| Arrays | Content |
|---|---|
| `species` | The 37 species names |
| `T`, `Y` | Temperature (K) and mass fractions of each state |
| `Y1_nominal` | Mass fractions after one 1 µs step of an adiabatic constant-pressure reactor with nominal FFCM-2 |
| `Y1_sample` | The same step with posterior sample 4 of FFCM-2 |
| `jac`, `jac_dB` | Exact one-step Jacobian d(ΔB)/dX computed by central differences and ΔB at the first 1000 states |

## Weights

`h2_network_A.npz` and `h2_network_C.npz` are weights of NN A and NN C in the project report. `ch4_nominal.npz` contains the weights of the nominal methane network and `ch4_sample04_finetuned.npz` is its fine-tuned variant for
posterior sample #4. Each file holds `W1`, `b1`, `W2`, ..., the standardization constants `x_mu`, `x_sd`, `y_mu` and `y_sd`, and `jac_rows` for the methane ones.

## Not included

The full methane data (1.33 million states, over 1 GB) exceed GitHub's file size limit. The Cantera data generation and the OpenFOAM coupling are part of an unpublished research codebase and are available on request.
