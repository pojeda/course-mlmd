# From Classical Force Fields to Machine-Learning Potentials

## Introduction

Molecular dynamics (MD) simulations of minerals, mineral–water interfaces, biomolecules, and electrolyte solutions have traditionally relied on classical force fields.
These force fields have been extremely successful because they allow us to simulate systems containing hundreds of thousands or even millions of 
atoms over relatively long time scales.

For a classical force-field developer, the potential energy is normally written as a sum of physically motivated analytical contributions, schematically,

$$
E_{\mathrm{FF}}=E_{\mathrm{bonded}}+E_{\mathrm{vdW}}+E_{\mathrm{Coulomb}}.
$$

For an isolated set of point charges $q_i$, separated by distances $r_{ij}$ in vacuum, the Coulomb energy is

$$
E_{\mathrm{Coulomb}}=\sum_{i<j}\frac{q_iq_j}{4\pi\epsilon_0 r_{ij}}.
$$

Here $\epsilon_0$ is the vacuum permittivity. For periodic ionic systems, the sum must account for periodic images, for example by Ewald summation or particle mesh Ewald (PME).

The Lennard-Jones potential combines short-range repulsion with an attractive dispersion term. For each pair, $\epsilon_{ij}$ is the well depth and $\sigma_{ij}$ is the separation at which the pair energy is zero.

$$
E_{\mathrm{LJ}}=\sum_{i<j}4\epsilon_{ij}\left[\left(\frac{\sigma_{ij}}{r_{ij}}\right)^{12}-\left(\frac{\sigma_{ij}}{r_{ij}}\right)^6\right].
$$

For mineral systems, one may additionally introduce harmonic bonds, angle terms, Buckingham potentials, polarization models, three-body terms, or other 
specialized interactions.

In a conventional force field, **we choose analytical terms with a prescribed dependence on the coordinates**. Force-field development
then consists largely of determining appropriate parameters such as charges, equilibrium distances, force constants, and van der Waals parameters.

Machine-learning potentials change this philosophy. Instead of asking:

> What analytical potential should I use to represent an Fe–O or Si–O interaction?

one can ask:

> Can we learn the potential-energy surface directly from electronic-structure calculations?

This is the central idea behind machine-learning interatomic potentials. We still choose a model class, its inputs, its symmetries and its range of interaction.

## From analytical force fields to learned potential-energy surfaces

Consider a system containing $N$ atoms. One can describe the configuration using the atomic coordinates
$\mathbf R =\{\mathbf r_1,\mathbf r_2,\ldots,\mathbf r_N\},$ the atomic numbers $\mathbf Z =\{Z_1,Z_2,\ldots,Z_N\},$
and, for a periodic system, the simulation-cell matrix $\mathbf H.$

An ML potential attempts to construct a function $E_\theta=E_\theta(\mathbf R,\mathbf Z,\mathbf H),$
where $\theta$ represents the parameters of the neural network or another machine-learning model.

Here we use reference data from density functional theory (DFT). Suppressing the species and cell arguments for brevity, our goal is

$$
E_\theta(\mathbf R)\approx E_{\mathrm{DFT}}(\mathbf R).
$$

Accurate energies at a few configurations do not guarantee accurate forces between them. For MD, we also want the potential-energy
surface to have the correct derivatives. The force acting on atom $i$ is

$$
\mathbf F_i=-\frac{\partial E}{\partial\mathbf r_i}.
$$

Therefore, a useful ML potential should satisfy

$$
-\frac{\partial E_\theta}{\partial\mathbf r_i}\approx \mathbf F_i^{\mathrm{DFT}}.
$$

Together with masses, initial conditions and any constraints, forces determine how the coordinates evolve in MD.
Adding a constant to the energy leaves the forces unchanged. In this sense, an ML potential is still a force field.
What changes is the representation of the potential-energy surface.

## Locality and atomic environments

Many modern ML potentials approximate the total energy by a sum of contributions from local atomic environments,

$$
E_{\mathrm{ML}}=\sum_{i=1}^{N} E_i.
$$

Each contribution depends on the central species and its surroundings. These contributions need not be uniquely determined by the total energy.

$$
E_i = f_\theta(Z_i,\mathcal N_i),
$$

where, for a nonperiodic system, we can represent the neighborhood by the following collection of species and relative positions,

$$
\mathcal N_i=\left\{(Z_j,\mathbf r_j-\mathbf r_i): j\ne i,\ r_{ij}<r_c\right\}.
$$

Here $r_c$ is the cutoff radius. For a periodic cell, use all relevant images within the cutoff, as on Day 3. Exclude only the central atom in its own cell.
A smooth cutoff helps keep forces continuous. Message passing can extend the effective range over several neighbor hops.

This construction has several useful properties. It makes the computational cost approximately linear with system size at fixed density, cutoff, and model 
complexity, allows models trained on relatively small configurations to be applied to larger systems, and naturally represents local chemical environments.

For a mineral, the network may therefore encounter environments such as

$$
\mathrm{Si-O-Si},
\qquad
\mathrm{Si-O-Al},
\qquad
\mathrm{Fe-O},
\qquad
\mathrm{Al-OH},
\qquad
\mathrm{Na-O_{water}},
$$

without us explicitly writing separate analytical terms for each one.

The network learns how those environments contribute to the energy from the training data.

This does **not**, however, mean that all physics is automatically learned correctly. Long-range electrostatics, for example, deserves special attention in 
mineral systems, as we will discuss later.

## ANI as an introduction to ML potentials

The ANI family of neural-network potentials provides an example of a local energy model
[Chem. Sci. (2017) 8 (4): 3192–3203; J. Chem. Theory Comput. (2020) 16 (7): 4192–4202].

ANI represents the environment around each atom using descriptors traditionally called atomic environment vectors. These descriptors encode radial and angular
information about neighboring atoms. Conceptually, we can write

$$
E =\sum_i NN_{Z_i}(G_i),
$$

where $G_i$ describes the environment around atom $i$, and $NN_{Z_i}$ is a neural network associated with its chemical element.

TorchANI implements ANI models in PyTorch. The [GROMACS 2026.0 example][gromacs-nnpot] shows how to export a compatible ANI-2x wrapper
with TorchScript. Check the package versions used for the export and the simulation.

In the ANI-2x example, GROMACS supplies coordinates and atomic numbers. The wrapper converts distances to the units expected by ANI
and converts the predicted energy back to GROMACS units.

However, ANI-2x has an extremely important limitation for our application.

ANI-2x supports $\mathrm{H,\ C,\ N,\ O,\ F,\ S,\ Cl}$ according to the [TorchANI element definitions][torchani].

These elements cover many neutral organic molecules. Element coverage alone does not establish accuracy for ions, reactive states or condensed phases.

Consider, for example, a hydrated mineral containing $\mathrm{Fe,\ Si,\ Al,\ O,\ H,\ Na}.$

ANI-2x recognizes O and H but does not provide models for Fe, Si, Al, or Na.

Therefore, ANI-2x cannot simply be applied to the complete mineral–water–sodium system.

This illustrates an important distinction:

> The capabilities of an ML architecture and the capabilities of a particular pretrained model are not the same thing.

An architecture might theoretically represent many elements, but a pretrained model is only meaningful within the chemical space represented during its training.

## MACE for mineral systems

For materials simulations, architectures such as MACE offer a flexible way to represent many-body interactions.

[MACE](https://proceedings.neurips.cc/paper/2022/hash/4a36c3c51af11ed9f34615b81edb5bbc-Abstract-Conference.html) combines the atomic cluster expansion introduced on Day 3 with equivariant message passing
[Advances in Neural Information Processing Systems 35 (NeurIPS 2022)].

The word *equivariant* is important. Physical energies should be invariant under rotation,

$$
E(\mathbf R,\mathbf H)=E(\mathcal R\mathbf R,\mathcal R\mathbf H),
$$

where $\mathcal R$ is a rotation applied to all atomic positions and lattice vectors (stored as columns). Rotate any external fields consistently as well.

Forces, however, are vectors and must rotate with the system,

$$
\mathbf F_i(\mathcal R\mathbf R,\mathcal R\mathbf H)=\mathcal R\mathbf F_i(\mathbf R,\mathbf H).
$$

Modern equivariant neural networks build these symmetry properties into the architecture rather than requiring the network to learn them purely from data.

MACE constructs increasingly sophisticated representations of the environment surrounding each atom using information exchanged between neighboring atoms. 
Very schematically, one can think of an atomic energy as containing contributions associated with increasingly complex many-body environments,

$$
E_i \sim E_i^{(0)}+\sum_{j\ne i} E_{ij}^{(1)}+\sum_{\substack{j<k\\j,k\ne i}}E_{ijk}^{(2)}+\cdots.
$$

The superscripts count neighbors in this schematic expansion. A term with two neighbors involves three atoms including the center. MACE encodes these correlations through products of learned features.

For example, the contribution assigned to an oxygen site in a mineral need not depend solely on its distance to one silicon atom. Its local energy
can depend on coordination geometry, neighboring Al or Fe substitutions, hydroxylation, water molecules, ions, and many other factors.

## Training our own mineral ML potential

Suppose our target simulation contains

$$
\boxed{\mathrm{Fe,\ Si,\ Al,\ O,\ H,\ Na}}.
$$

Rather than trying to force ANI-2x to describe this chemical space, we could train a model such as MACE specifically for it.

Before training the network, decide which compositions, temperatures, pressures and surface states the model should cover.

The next task is **constructing the reference dataset**.

We need atomic configurations representative of the states that the eventual molecular-dynamics simulation will explore. For a mineral–water system, that might 
include:

- bulk mineral structures;
- relaxed and distorted lattices;
- different Al/Si substitutions;
- Fe-containing environments;
- hydroxylated surfaces;
- mineral–water interfaces;
- different water coverages;
- solvated Na ions;
- Na approaching the mineral surface;
- surface-bound Na;
- defects;
- strained structures;
- thermally distorted configurations.

For each configuration, we perform a consistent electronic-structure calculation, typically using DFT, obtaining

$$
\mathbf R \longrightarrow \left\{E_{\mathrm{DFT}},\mathbf F_{\mathrm{DFT}},\boldsymbol{\sigma}_{\mathrm{DFT}}\right\},
$$

where $\boldsymbol{\sigma}$ is the stress tensor for a periodic configuration. Record the sign convention and units. Stress and virial differ by a volume factor and may differ in sign.

For Fe-containing systems, the reference calculations must also treat relevant spin states and oxidation environments consistently. A coordinate-only model cannot
distinguish multiple electronic states of an identical geometry without additional state information.

The same electronic-structure methodology should normally be used throughout the dataset. Otherwise the ML potential is being asked to reproduce an inconsistent 
potential-energy surface.

## Training is still force-field fitting

For classical force-field developers, it is useful to think of ML training as another parameterization procedure.

Instead of optimizing parameters such as

$$
q_i,\quad \sigma_{ij},\quad \epsilon_{ij},\quad k_b,
$$

we optimize thousands or millions of neural-network parameters,

$$
\theta = \{\theta_1,\theta_2,\ldots,\theta_M\}.
$$

For one periodic configuration, a loss function can combine energy, force and stress errors. The weights $w_E,w_F,w_\sigma$ must account for their different units and numerical scales.

$$
\mathcal L = w_E\mathcal L_E +w_F\mathcal L_F +w_\sigma\mathcal L_\sigma.
$$

For a dataset with varying system size, one option is to use the squared error in energy per atom,

$$
\mathcal L_E =\left(\frac{E_{\mathrm{ML}}-E_{\mathrm{DFT}}}{N}\right)^2,
$$

and the mean squared error over the $3N$ Cartesian force components,

$$
\mathcal L_F =\frac{1}{3N}\sum_{i=1}^{N}\left\|\mathbf F_i^{\mathrm{ML}}-\mathbf F_i^{\mathrm{DFT}} \right\|_2^2.
$$

For stress, one option is $\mathcal L_\sigma=\frac{1}{6}\sum_{a\le b}(\sigma_{ab}^{\mathrm{ML}}-\sigma_{ab}^{\mathrm{DFT}})^2$ over the six independent components of a symmetric tensor. Average the combined loss across configurations. Omit the stress term when no reference stresses are available.

Small systematic force errors can accumulate during MD. Keep this limitation in mind when reading a test score.

$$
\boxed{\text{Low test-set RMSE does not necessarily mean a good force field.}}
$$

A random split of adjacent trajectory frames can give an optimistic error. Hold out entire trajectories, surface structures or thermodynamic conditions to test the intended use case.

## The extrapolation problem

Suppose we train exclusively using equilibrium configurations of a mineral at 300 K.

The resulting model may be extremely accurate close to those configurations.

But during an MD simulation an atom might enter an unusual geometry because of thermal fluctuations, surface rearrangement, ion adsorption, or simply numerical noise.

If the model has never seen anything remotely similar, its prediction is an extrapolation.

Unlike many classical potentials, a neural network does not necessarily become strongly repulsive simply because two atoms approach each other too closely unless this behavior is represented by its architecture or training data.

The network can therefore produce an unphysical low-energy configuration or enormous forces.

A training set intended to support stable dynamics should consequently contain more than equilibrium structures. We want something closer to

$$
\text{training space}=\text{equilibrium}+\text{thermal distortions}+\text{strained configurations}+\text{interfaces}+\text{unusual local environments}.
$$

This is where **active learning** becomes particularly useful.

Train an initial potential, run short MD trajectories and use an uncertainty indicator such as ensemble disagreement to select new configurations for DFT calculations. Models can agree and still be wrong, so check the indicator against reference errors.

The cycle becomes

$$
\mathrm{DFT} \rightarrow \mathrm{training}\rightarrow \mathrm{MD} \rightarrow \mathrm{uncertain\ configurations}\rightarrow \mathrm{DFT}\rightarrow \cdots
$$

This is analogous to discovering during classical force-field development that a particular structural environment is poorly represented and adding new reference data to constrain it.

## Connecting an ML potential to GROMACS

The next question is how we actually use such a model during molecular dynamics.

GROMACS 2026 provides the **NNPot** interface for neural-network potentials and requires a compatible LibTorch build. See the [GROMACS NNPot documentation][gromacs-nnpot].

Conceptually, during each MD step GROMACS has the coordinates $\mathbf R(t).$

These coordinates, together with information such as atomic numbers and the periodic cell, are passed to a PyTorch/TorchScript model:

$$
\{\mathbf R,\mathbf Z,\mathbf H,\mathrm{PBC}\}\longrightarrow E_{\mathrm{ML}}.
$$

For an energy-only model, GROMACS uses automatic differentiation with respect to the first input tensor. Put the positions first so the atomic forces are

$$
\mathbf F_i=-\frac{\partial E_{\mathrm{ML}}}{\partial\mathbf r_i}.
$$

GROMACS can then integrate Newton's equations,

$$
m_i\frac{d^2\mathbf r_i}{dt^2}=\mathbf F_i,
$$

just as it would with a classical potential.

The integrator itself does not need to know whether the forces came from a Lennard-Jones expression, PME electrostatics, or a neural network.

## TorchScript as the interface

A convenient feature of the GROMACS implementation is that the ML model can be provided as a **TorchScript model**.

The following is a method signature for a wrapper. It omits the model and its implementation. See the [complete ANI-2x example][gromacs-nnpot] for a working pattern.

```python
def forward(
    self,
    positions,
    atomic_numbers,
    box=None,
    pbc=None
):
    ...  # Interface sketch; model evaluation is omitted.
```

One important responsibility of this wrapper is **unit conversion**.

GROMACS uses nanometers for length, whereas TorchANI expects ångströms (Å). The conversion is

$$
1\ \mathrm{nm}=10\ \mathring{\text{A}}.
$$

TorchANI returns energies in hartree, while GROMACS uses

$$
\mathrm{kJ\,mol^{-1}}.
$$

Thus we use approximately

$$
1\ E_h \approx 2625.5\ \mathrm{kJ\,mol^{-1}}.
$$

The wrapper therefore performs transformations such as

$$
\mathbf R_{\mathring{\text{A}}}=10\mathbf R_{\mathrm{nm}},
$$

and converts the periodic cell by the same length factor. It evaluates the network and converts the energy back to GROMACS units. Differentiating through both conversions gives the correct force units.
For explicit forces, convert separately. For instance, $1\,E_h/\mathring{\text{A}}\approx 26\,255\ \mathrm{kJ\,mol^{-1}\,nm^{-1}}$ by the chain rule.

After defining a complete scriptable wrapper and instantiating it as `model`, export it in evaluation mode.

```python
import torch
torch.jit.script(model.eval()).save("model.pt")
```

The order of inputs and the returned tensor or tensors must match NNPot. Use compatible PyTorch and LibTorch versions.

For a model trained in electronvolts, as is common in materials ML, the relevant energy conversion is instead approximately

$$
1\ \mathrm{eV}
\approx
96.4853\ \mathrm{kJ\,mol^{-1}}.
$$

**Exercise.** Show why a force of 0.20 eV/Å is approximately $193\ \mathrm{kJ\,mol^{-1}\,nm^{-1}}$. By what factor would you underestimate the force if you converted only the energy?

## Neighbor lists and GROMACS 2026

Local ML potentials require neighbors satisfying $r_{ij}<r_c$.

GROMACS already constructs neighbor lists for classical interactions.

This suggests a practical question.

> Why should an ML potential independently search the complete system for neighboring atoms?

GROMACS 2026.0 NNPot can provide `atom-pairs` and `pair-shifts`. Requesting pairs requires a positive cutoff in nm. See the [model-input options][gromacs-mdp].
A graph model must interpret the pair order, periodic shifts and length units consistently. Including the same neighbors twice or missing an image changes the prediction.

Conceptually,

$$
\text{GROMACS neighbor search}
\longrightarrow
\text{pair list}
\longrightarrow
\text{ML model}.
$$

The four-input example below leaves neighbor construction to the model. A wrapper that consumes GROMACS pairs needs additional inputs and a matching cutoff.

## Machine-learning potentials in LAMMPS

LAMMPS provides another route for using learned interatomic potentials in mineral simulations. The scientific workflow is the same: prepare reference data, fit or
fine-tune a model, validate it, and then use the model to calculate forces during MD. The software interface and model export format differ from those used by GROMACS.

### Model families and interfaces

LAMMPS exposes many ML potentials through `pair_style` commands. Despite the name, a pair style can implement a many-body potential; it does not imply that the 
energy is a sum of independent pair interactions.

| Model or interface | LAMMPS pair style | Main role |
| --- | --- | --- |
| SNAP | `snap` | Uses bispectrum descriptors with fitted linear or quadratic energy models; requires the ML-SNAP package. |
| Atomic cluster expansion (ACE) | `pace` | Evaluates supported ACE potentials; requires the ML-PACE package. |
| High-dimensional neural-network potentials | `hdnnp` | Connects to n2p2 models; requires the ML-HDNNP package and its library dependency. |
| General ML interface | `mliap` | Supports model/descriptor combinations or a unified Python model; requires ML-IAP and dependencies appropriate to the selected model. |

These are examples, not an exhaustive list. Each interface expects its own model files and build configuration. A `.pt` extension alone does not establish compatibility. See the official documentation for [SNAP][snap], [PACE][pace], [HDNNP][hdnnp], and [ML-IAP][mliap].

??? info "Advanced: a MACE model in LAMMPS through ML-IAP"

    MACE supports a dedicated LAMMPS interface and a unified ML-IAP route. The [MACE guide][mace-lammps] uses `create_lammps_model.py` with `--format=mliap` on a GPU. Its GPU workflow requires compatible MACE, Python, CUDA, cuEquivariance, CuPy and LAMMPS/Kokkos installations with ML-IAP Python support.

    The fragment below assumes a model for Fe, Si, Al, O, H and Na in eV and Å. Both filenames are placeholders. Use the Kokkos launch options for your build as described in the guide.

    ```lammps
    # Requires a compatible MACE/ML-IAP installation and exported model.
    units          metal
    atom_style     atomic
    boundary       p p p
    newton         on

    # The data file must define the box, coordinates, types, and masses.
    read_data      mineral_water.data

    pair_style     mliap unified mineral.model-mliap_lammps.pt 0
    pair_coeff     * * Fe Si Al O H Na

    # 0.0005 ps = 0.5 fs; validate this timestep for the actual system.
    timestep       0.0005
    thermo         100
    thermo_style   custom step temp pe ke etotal press

    # Evaluate the starting configuration before attempting dynamics.
    run            0
    ```

    This fragment assumes a fully periodic system and six atom types ordered as Fe, Si, Al, O, H, and Na. The `pair_coeff` element list maps **LAMMPS type IDs**, in
    numerical order, to chemical species. Change it to match the data file; an incorrect mapping can assign the wrong chemistry without changing the coordinates. The 
    final `0` on the `pair_style` line is the unified interface's ghost-neighbor flag, following the MACE example. It should not be changed without consulting the 
    interface requirements.

    This is a setup and single-point check, not a complete production script. It needs the actual model and structure files. Subsequent dynamics also require an 
    integration fix and appropriate initial velocities or a restart state. The `atomic` atom style suits this full-ML example; explicitly charged or bonded hybrid 
    models may require a different atom style.

### Units and validation

With `units metal`, LAMMPS uses ångströms for distance, electronvolts for energy, picoseconds for time, eV/Å for force, and bar for pressure. With `units real`, 
energy is expressed in kcal/mol and time in femtoseconds. The chosen unit system must agree with the model interface; do not assume that switching `units` 
automatically converts an arbitrary ML model. See the [LAMMPS unit definitions][units].

Before running long trajectories, compare the same configurations in LAMMPS and the model's original evaluation environment. Check total energies, forces, and, 
when required, stresses or virials, accounting for sign, volume, and unit conventions. Then test timestep convergence, energy conservation in NVE, and the 
structural properties relevant to the mineral–water system.

LAMMPS integration does not extend the model's training domain. It also does not supply missing long-range physics automatically. Adding a Coulomb term to a model 
fitted to total DFT energies can double-count interactions. A combined ML/classical model therefore needs a deliberate energy decomposition and consistent training 
targets, followed by validation of the coupled system.

## Full ML versus hybrid simulations

There are two conceptually different ways we might use an ML potential.

The first is to describe the complete system with ML:

$$
E_{\mathrm{total}}=E_{\mathrm{ML}}.
$$

For example, if we had trained a model covering $\mathrm{Fe,\ Si,\ Al,\ O,\ H,\ Na}$, we could potentially apply it to the entire mineral–water–ion system.

For a compatible wrapper accepting positions, atomic numbers, cell and periodicity in that order, the GROMACS `.mdp` options below use the model exported as `model.pt`.

```ini
nnpot-active       = true
nnpot-modelfile    = model.pt
nnpot-input-group  = System
nnpot-model-input1 = atom-positions
nnpot-model-input2 = atom-numbers
nnpot-model-input3 = box
nnpot-model-input4 = pbc
```

These are only the NNPot options. The topology must supply the correct atomic numbers. Use a validated mineral model for this system. The ANI-2x wrapper above cannot describe all six elements.

But replacing an established mineral force field completely is not necessarily the only interesting application.

A second possibility is a **hybrid ML/classical approach**.

For example, we might retain the classical description of a large mineral substrate while using ML for a chemically interesting region around a surface, defect, 
adsorbed species, or reactive site.

Conceptually,

$$
E_{\mathrm{total}}=E_{\mathrm{ML}}+E_{\mathrm{MM}}+E_{\mathrm{ML-MM}}.
$$

In GROMACS mechanical embedding, the ML and molecular mechanics (MM) subsystems are coupled through classical interactions, with link atoms where needed. Count each interaction only once.
The optional `electrostatic-model` embedding instead asks the model to handle electrostatic coupling and return forces for both subsystems. Validate the boundary treatment for the chosen chemistry.

This possibility is particularly interesting for developers of classical mineral force fields because ML does not necessarily have to replace decades of classical 
force-field development. It may instead complement it.

## The particular problem of electrostatics in minerals

There is one issue that deserves special attention in mineral systems: **long-range electrostatics**.

A local ML potential approximates each atomic contribution as $E_i=f_\theta(Z_i,\mathcal N_i)$ with a finite interaction range.

For a strictly local descriptor, atoms outside the cutoff do not explicitly enter that environment. Message passing can enlarge the effective range, but a finite 
receptive field still does not provide a general long-range electrostatic treatment.

Coulomb interactions, however, behave as

$$
E_{ij}^{\mathrm{Coulomb}}
\propto
\frac{q_iq_j}{r_{ij}},
$$

and therefore do not suddenly disappear at 5 or 6 Å.

This is particularly relevant for systems containing:

- charged mineral surfaces;
- isomorphic substitutions;
- counterions;
- electrolyte solutions;
- electric double layers;
- protonated and deprotonated sites.

A local model can implicitly reproduce electrostatic effects represented within its training configurations, but this does not automatically mean that it has learned 
the correct long-range behavior under different conditions.

For example, suppose we train only at one surface charge and one Na concentration. We should not automatically assume that the resulting local model will correctly predict behavior at a very different ionic strength.

This is an area where classical force-field expertise becomes especially valuable. Classical models already have well-developed treatments for long-range electrostatics,
including Ewald summation and PME.

Some modern ML architectures therefore combine learned short-range interactions with explicit electrostatic or charge models.

For mineral applications, deciding how to represent electrostatics may be just as important as choosing between MACE, ANI, NequIP, or another neural-network 
architecture.

## Validation: think like a force-field developer

One of the most important messages is that ML potential validation should not stop with a machine-learning metric.

Suppose the reported root-mean-square error per Cartesian force component is

$$
\mathrm{RMSE}_{F}=30\ \mathrm{meV/\mathring{\text{A}}}.
$$

Ask which structures and elements contributed to the average. A low overall error may hide large errors for a rare surface site or a mobile ion.

For the bulk mineral, we might examine lattice parameters,

$$
a,\ b,\ c,\ \alpha,\beta,\gamma,
$$

as well as density, elastic properties, structural distributions, defect energies and vibrational properties.

For the mineral–water interface, we can examine density profiles and radial distribution functions such as

$$
g_{\mathrm{O_{surface}-O_{water}}}(r).
$$

For an inhomogeneous interface, define the reference region and normalization of the pair distribution. Also test water orientation, adsorption energies, hydration structures and surface relaxation.

For sodium we might examine

$$
g_{\mathrm{Na-O_{water}}}(r),
$$

coordination numbers, hydration-shell structure, residence times, diffusion, and adsorption at surface sites.
If chemical reactions are expected, such as proton transfer, we need explicit validation of those reactions.
We should also perform stability tests.

In an NVE simulation, particle number, volume and total energy are fixed in the ideal dynamics. With finite time steps, monitor the sum

$$
E_{\mathrm{total}}=E_{\mathrm{kinetic}}+E_{\mathrm{potential}}
$$

for bounded fluctuations. Its long-term drift should be close to zero,

$$
\frac{E_{\mathrm{total}}(t_2)-E_{\mathrm{total}}(t_1)}{t_2-t_1}\approx 0.
$$

Estimate the drift by fitting a slope over many samples and repeat with a shorter time step. A systematic trend may reflect integration error, limited precision, neighbor treatment or inconsistent energies
and forces. Energy conservation alone cannot establish that the potential reproduces the correct physics.

## Classical force fields and ML potentials are complementary

Classical force-field development provides a useful starting point for selecting reference data and testing learned potentials, particularly for
mineral simulations.

Classical mineral force fields embody substantial physical and chemical knowledge:

- how electrostatics should be represented;
- which structural observables matter;
- what transferability means;
- which mineral environments are difficult;
- how substitutions affect local structure;
- how water behaves at mineral surfaces;
- what experimental data provide meaningful validation.

Machine learning does not make this expertise obsolete.

Instead, it changes where some of the modeling decisions occur.

In a traditional force field we spend considerable effort designing and parameterizing quantities such as

$$
q_i,\quad \sigma_{ij},\quad \epsilon_{ij},\quad k_b,\quad r_0.
$$

With an ML potential, some of that effort moves toward designing

$$
\boxed{
\text{reference data}
+
\text{model architecture}
+
\text{training strategy}
+
\text{validation domain}
}.
$$

The training dataset effectively becomes part of the definition of the force field.

## A practical workflow for mineral systems

A realistic development workflow could begin with an existing classical mineral force field.

We first use that force field, experimental structures and chemical intuition to identify the relevant configuration space:

$$
\text{bulk}+\text{surface}+
\text{water}+\text{ions}+\text{defects}.
$$

Representative structures are evaluated with DFT to obtain energies and forces,

$$
\{\mathbf R_k\}\xrightarrow{\mathrm{DFT}}\{E_k,\mathbf F_k,\boldsymbol{\sigma}_k \}.
$$

Split by trajectory or structural family before fitting, and keep a final independent test set separate from active learning and model selection.
Train the model and compare validation energies, forces and stresses with electronic-structure calculations outside the MD engine.
If satisfactory, it is exported into a form compatible with GROMACS NNPot or the chosen LAMMPS interface and used for short MD simulations.
Those simulations may reveal configurations that were poorly represented in the original dataset.
Select new configurations from development runs, obtain DFT labels, add them to the training set and repeat validation.

The development cycle therefore becomes

$$
\boxed{\mathrm{DFT}\rightarrow \mathrm{ML\ training}\rightarrow \mathrm{validation}\rightarrow
\mathrm{MD}\rightarrow \mathrm{new\ configurations}\rightarrow \mathrm{DFT}}.
$$

After fixing the model and the simulation settings, evaluate them on the untouched test cases and compare relevant observables with independent data before longer production runs.

This is not fundamentally different from iterative classical force-field development. What has changed is the mathematical representation of the potential and 
the amount of reference data we can incorporate.

## Final perspective

The ANI example illustrates the interface between a neural-network potential and GROMACS. A compatible wrapper must handle input order,
unit conversion, TorchScript export and a consistent definition of energies and forces.
But ANI-2x is not a general mineral potential because its elemental coverage does not include elements such as Si, Al, Fe or Na.
For mineral applications, architectures such as MACE can be
trained specifically for the chemistry we need.

For $\mathrm{Fe,\ Si,\ Al,\ O,\ H,\ Na}$, the training set must cover the relevant coordination environments, charge states, surfaces and solution conditions.

The fundamental scientific question is the same in both approaches.

For classical force fields we ask:

$$
\boxed{
\text{Does my analytical potential reproduce the physics I care about?}
}
$$

For machine-learning potentials we must ask exactly the same thing:

$$
\boxed{
\text{Does my learned potential reproduce the physics I care about?}
}
$$

A force RMSE summarizes errors on a particular set of configurations. Running the model in GROMACS or LAMMPS tests the software interface.
The remaining question is whether the resulting dynamics reproduce the observables of interest.

For mineral simulations, successful model development combines classical force-field expertise, representative reference data, a suitable ML architecture, and rigorous 
physical validation.

## Software documentation

- [GROMACS 2026 NNPot][gromacs-nnpot]
- [GROMACS 2026 molecular-dynamics parameters][gromacs-mdp]
- [LAMMPS ML-IAP][mliap]
- [MACE in LAMMPS with ML-IAP][mace-lammps]
- [LAMMPS SNAP][snap], [PACE][pace], and [HDNNP][hdnnp]
- [LAMMPS units][units]

[gromacs-nnpot]: https://manual.gromacs.org/documentation/2026.0/reference-manual/special/nnpot.html
[gromacs-mdp]: https://manual.gromacs.org/documentation/2026.0/user-guide/mdp-options.html
[mliap]: https://docs.lammps.org/pair_mliap.html
[mace-lammps]: https://mace-docs.readthedocs.io/en/latest/guide/lammps_mliap.html
[snap]: https://docs.lammps.org/pair_snap.html
[pace]: https://docs.lammps.org/pair_pace.html
[hdnnp]: https://docs.lammps.org/pair_hdnnp.html
[units]: https://docs.lammps.org/units.html

[torchani]: https://aiqm.github.io/torchani/api_autogen/torchani.utils.html
