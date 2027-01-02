# Machine Learning for Molecular Systems

## Learning Objectives

* Explain how machine learning complements experiments and molecular simulations
* Compare molecular representations and identify the information each preserves or omits
* Calculate molecular descriptors and use them to predict chemical properties
* Work with chemical databases and evaluate models without data leakage
* Describe representations for crystals and other periodic materials
* Recognize the limitations of molecular machine learning and assess generalization

??? info "Running the Python Examples"

    The examples use Python, NumPy, pandas, Matplotlib, and scikit-learn.
    Molecular exercises additionally require RDKit, while specialized sections
    use packages such as SELFIES, Biopython, ASE, NetworkX, pymatgen, Matminer, SHAP or DeepChem.
    Install only what you need in the active kernel, for example `%pip install selfies biopython ase networkx`. The database examples use `pubchempy` and `chembl_webresource_client`.
    Some exercises download public datasets or protein structures and therefore
    require an internet connection. 

## 1. Introduction to ML in Molecular Systems

### 1.1 Why Machine Learning for Molecules?

Chemical space is vast. A frequently cited order-of-magnitude estimate suggests that
as many as $10^{60}$ small, drug-like molecular structures could be possible under
particular chemical constraints (Med. Res. Rev., 16, 3–50, 1996). This figure is
an illustrative estimate, not a count of all synthesizable compounds. Exhaustively
exploring even a tiny fraction of this space is impractical. Conventional research
often relies on approaches such as:

* Synthesizing and experimentally evaluating compounds individually, which can be costly and time-consuming
* Performing quantum mechanical calculations for candidate molecules, which
  may require substantial computational resources
* Using iterative trial-and-error experiments, which can involve many unsuccessful candidates

Machine learning (ML) can complement these approaches by learning relationships
from experimental and computational data. Its predictions are useful primarily
within the chemical and physical conditions represented by the training data.

**Predict Molecular Properties Computationally**

* Estimate properties such as solubility, toxicity, and binding affinity before experimental testing
* Screen large collections of candidate molecules computationally prior to synthesis
* Reduce the number of expensive experiments or simulations required during early-stage discovery

**Identify Structure-Property Relationships**

* Identify molecular characteristics associated with particular properties
* Help reveal relationships between molecular structure and biological or chemical behavior
* Apply knowledge learned from one group of molecules to related chemical families

**Explore Chemical Space More Efficiently**

* Search extremely large molecular spaces using data-driven strategies
* Prioritize promising candidates for further computational or experimental investigation
* Identify new molecular scaffolds and chemical structures beyond previously studied compounds

**Accelerate Discovery Workflows**

* Pharmaceutical development often requires many years of experiments and clinical testing
* ML can reduce the computational and experimental burden of screening and prioritization
* Faster candidate generation does not eliminate the need for synthesis, validation,
  safety assessment, or clinical studies

### 1.2 Success Stories

**COVID-19 Drug Repurposing**

During the COVID-19 pandemic, computational drug-repurposing approaches were
used to prioritize existing therapies. Baricitinib, originally used to treat
rheumatoid arthritis, was proposed as a candidate through a combination of
knowledge-based and AI-assisted analysis. Subsequent clinical evidence supported
its use against COVID-19. This example illustrates how computational hypotheses
can guide experiments, rather than replace clinical evaluation.

**Antibiotic Discovery**

In 2020, researchers used a machine learning model trained on compounds with known antibacterial 
activity to identify [halicin](https://pubmed.ncbi.nlm.nih.gov/32084340/) as a promising antibiotic candidate. Halicin has a chemical structure
that differs substantially from those of many conventional antibiotics and showed activity against 
several drug-resistant bacterial species. This study demonstrated how machine learning can search 
chemical space for candidates that may be difficult to identify using traditional screening strategies.

**Materials Science**

Machine learning has also become an important tool for accelerating materials discovery. In battery 
research, data-driven models can help prioritize promising electrolyte and electrode materials from 
large candidate spaces. ML methods can also provide rapid approximations of properties such as thermal 
conductivity that might otherwise require expensive simulations. Similar approaches are being applied 
to the discovery and optimization of photovoltaic, catalytic, and other functional materials.

### 1.3 Key Challenges in Molecular ML

#### High Dimensionality

Molecular systems can be described by large numbers of variables, including atomic identities, 
three-dimensional coordinates, conformational degrees of freedom, electronic information, and other 
physicochemical properties. Using all of this information directly can lead to complex and computationally 
demanding models. An important challenge is therefore to construct compact molecular representations 
that preserve the structural and chemical information required for accurate predictions.

#### Data Scarcity

Compared with fields such as computer vision, many molecular machine learning problems have relatively 
limited amounts of labeled data. Experimental measurements can be expensive, slow, or difficult to obtain, 
and available datasets may contain only thousands or tens of thousands of compounds. Approaches such as 
transfer learning, self-supervised learning, data augmentation, and semi-supervised learning can help 
make better use of limited labeled datasets.

#### Physical Constraints

Molecular models must respect physical and chemical constraints relevant to
their prediction task. These may include valid atomic valences, conservation
laws, and symmetries under translation, rotation, and permutation of equivalent
atoms. For example, the potential energy of an isolated molecule is invariant to rigid rotation,
whereas a predicted force vector should rotate with the molecule. Equivariant
architectures encode such transformation rules, while energy-conserving force
models can obtain forces from the negative gradient of a learned potential energy, $\mathbf{F}_i=-\nabla_{\mathbf{r}_i}E$.

#### Interpretability Requirements

In scientific applications, understanding why a model produces a particular prediction can be almost as 
important as the prediction itself. Identifying the molecular features or structural regions associated 
with a predicted property can support hypothesis generation, model validation, and experimental design. 
Methods such as feature importance and input attribution can help researchers
examine model behavior. However, an importance score or attention weight is
not, by itself, evidence of a causal chemical mechanism.

#### Distribution Shift

Molecular models may perform well on compounds similar to those used during training but become less reliable 
when applied to unfamiliar regions of chemical space. New scaffolds, uncommon functional groups, different 
molecular sizes, or target values outside the training distribution can all lead
to reduced predictive performance.
Strategies such as uncertainty quantification, active learning, domain adaptation, and carefully designed 
dataset splits can help identify and reduce the effects of distribution shift.

#### Dependence on Process Conditions

Many properties important in chemical engineering are not determined by molecular
structure alone. Solubility, reaction rates, phase equilibria, adsorption, and
transport behavior can also depend on temperature, pressure, concentration, and
the surrounding chemical environment. A useful model may therefore require
both molecular descriptors and operating conditions as inputs:

$$
\hat{y} = f_{\theta}(\mathbf{x}_{\mathrm{mol}}, T, P, \mathbf{c}),
$$

where $\mathbf{x}_{\mathrm{mol}}$ describes the molecule, $T$ is temperature, $P$
is pressure, and $\mathbf{c}$ contains relevant composition variables.
Units, measurement conditions, and the limits of the training range should
be recorded carefully to avoid misleading predictions.


## 2. Molecular Representations

The choice of representation determines which aspects of a system are available
to a model. Different representations preserve different combinations of
composition, chemical connectivity, geometry, and periodic structure. No single
representation is optimal for every prediction task.

### 2.1 SMILES (Simplified Molecular Input Line Entry System)

SMILES is a text-based notation that encodes atoms, bonds, branches, and rings
in a molecular graph (J. Chem. Inf. Comput. Sci. 1988, 28, 31–36).

#### Basic SMILES Syntax

**Simple molecules**:

```text
Methane:    C
Ethanol:    CCO
Benzene:    c1ccccc1   (lowercase c indicates aromatic carbon)
Water:      O
```

**Branches**:

```text
Isobutane:    CC(C)C
                └─ atoms inside parentheses represent a branch
```

**Double and triple bonds**:

```text
Ethene:     C=C
Ethyne:     C#C
CO2:        O=C=O
```

**Rings**:

```text
Cyclohexane:    C1CCCCC1
                └─ matching ring numbers indicate a ring-closure bond

Naphthalene:    c1ccc2ccccc2c1
                └─ fused aromatic rings
```

**Stereochemistry**:

```text
Chiral alanine:    N[C@@H](C)C(=O)O
                     └─ @ and @@ specify tetrahedral chirality
```

The symbols `@` and `@@` describe the orientation of atoms around a tetrahedral
stereocenter relative to their order in the SMILES string. They should not be
interpreted directly as `R` and `S`; the absolute configuration must be determined
from the molecular connectivity and CIP priority rules.

Note that in:

```text
c1ccccc1
```

lowercase `c` means **aromatic carbon**. Other aromatic atoms can also appear in 
lowercase, such as `n` for aromatic nitrogen.

#### Working with SMILES in Python

??? note "Example"

    ```python
    from rdkit import Chem
    from rdkit.Chem import Draw
    import matplotlib.pyplot as plt

    # Create molecule from SMILES
    smiles = "CC(=O)Oc1ccccc1C(=O)O"  # Aspirin
    mol = Chem.MolFromSmiles(smiles)

    # Check validity before calculating properties or drawing the molecule.
    if mol is None:
        raise ValueError(f"Invalid SMILES: {smiles}")

    print(f"Parsed aspirin with {mol.GetNumHeavyAtoms()} heavy atoms (hydrogens omitted)")

    # Visualize
    img = Draw.MolToImage(mol, size=(300, 300))
    plt.imshow(img)
    plt.axis('off')
    plt.title('Aspirin')
    plt.savefig('aspirin.png', dpi=300, bbox_inches='tight')
    plt.close()

    # Get RDKit's canonical SMILES for this parsed molecular structure.
    canonical_smiles = Chem.MolToSmiles(mol)
    print(f"Canonical SMILES: {canonical_smiles}")

    # Generate randomized SMILES (useful for data augmentation).
    # doRandom=True picks a random starting atom, and canonical=False
    # disables canonical atom ranking; use them together. Repeated outputs
    # are possible, and the generated strings represent the same molecule.
    for i in range(5):
        random_smiles = Chem.MolToSmiles(mol, canonical=False, doRandom=True)
        print(f"Random SMILES {i+1}: {random_smiles}")
    ```

#### Advantages of SMILES

- **Compact**: Short strings for complex molecules
- **Human-readable**: Chemists can interpret them
- **Widely used**: Most databases provide SMILES
- **Easy to store**: Plain text format

#### Limitations of SMILES

- **Not unique**: A molecular graph can have several valid SMILES strings.

```python
# All represent ethanol:
from rdkit import Chem

smiles_variants = ["CCO", "OCC", "C(O)C"]
# Canonicalization gives a consistent string for the same parsed graph,
# but does not automatically harmonize protonation states or tautomers.
canonical = [Chem.MolToSmiles(Chem.MolFromSmiles(s)) for s in smiles_variants]
print(canonical)  # All three strings give CCO.
```

- **No explicit 3D coordinates**: SMILES can specify stereochemistry, including tetrahedral configurations
(`@` / `@@`) and double-bond geometry (forward slashes and backslashes). Even when stereochemistry is specified, the
string carries no atomic coordinates.

```python
# Same connectivity, opposite chirality (mirror images).
# The @ / @@ tags encode the two configurations at the stereocenter;
# swapping them inverts the chirality. SMILES still stores no coordinates.
alanine_a = "N[C@@H](C)C(=O)O"
alanine_b = "N[C@H](C)C(=O)O"
# RDKit can assign the CIP (R/S) label:
from rdkit import Chem
for s in (alanine_a, alanine_b):
    m = Chem.MolFromSmiles(s)
    Chem.AssignStereochemistry(m, cleanIt=True, force=True)
    print(s, m.GetAtomWithIdx(1).GetPropsAsDict().get("_CIPCode"))
```

- **Sequence-based**: Hard to capture graph structure directly.

- **Syntax-sensitive**: A small change may produce a different valid molecule
  or an invalid string.

```python
from rdkit import Chem

valid = "CCO"
invalid = "C1CCC"  # Unmatched ring-closure digit.
print(Chem.MolFromSmiles(valid) is not None)  # True
print(Chem.MolFromSmiles(invalid) is None)  # True. RDKit also reports the expected parse error.
```

### 2.2 SELFIES (Self-Referencing Embedded Strings)

SELFIES (Self-Referencing Embedded Strings) is a molecular string representation
designed so that token sequences drawn from a supported alphabet decode into
syntactically valid molecular graphs under the SELFIES semantic constraints
(Mach. Learn.: Sci. Technol. 1, 045024, 2020). This property is useful for
molecular generation, but it does not guarantee chemical stability,
synthesizability, biological activity, or an experimentally isolable molecule.

??? note "Example"

    ```python
    import selfies as sf
    from rdkit import Chem

    # Convert SMILES to SELFIES
    smiles = "CCO"
    selfies_str = sf.encoder(smiles)
    print(f"SMILES: {smiles}")
    print(f"SELFIES: {selfies_str}")

    # Convert SELFIES back to SMILES
    smiles_back = sf.decoder(selfies_str)
    print(f"Back to SMILES: {smiles_back}")

    # Verify it's a valid molecule
    mol = Chem.MolFromSmiles(smiles_back)
    print(f"Valid molecule: {mol is not None}")
    ```

### 2.3 Molecular Fingerprints

Molecular fingerprints are numerical representations that encode structural information 
about a molecule, typically as fixed-length binary or count vectors. They are widely used 
in cheminformatics because they provide compact representations that can be efficiently 
compared or used as input features for machine learning models.

#### Morgan Fingerprints and ECFP

Morgan fingerprints are circular molecular fingerprints based on the Morgan algorithm. 
Extended-Connectivity Fingerprints (ECFPs) are a widely used implementation of this general 
approach. They represent a molecule by describing the local chemical environments surrounding 
its atoms at progressively larger distances.

The procedure begins by assigning each atom an initial identifier derived from properties such 
as atomic number, bonding, charge, and connectivity. During successive iterations, information 
from neighboring atoms is incorporated into each identifier. Each iteration therefore describes 
a larger circular environment around the central atom.

The resulting identifiers represent molecular substructures. In practical implementations, these 
identifiers are commonly hashed or folded into a fixed-length fingerprint vector. A binary 
fingerprint records whether particular environments are present, whereas a count fingerprint 
can record how many times they occur. Because multiple identifiers can map to the
same position, hashed fingerprints may contain collisions.

Morgan fingerprints are commonly used for molecular similarity searches, clustering, virtual 
screening, classification, regression, and other machine learning applications.

**Algorithm:**

1. Assign an initial identifier to each atom using selected atomic and bonding properties.
2. Examine the neighborhood surrounding each atom within a specified radius.
3. Iteratively update the identifiers by incorporating information from neighboring atoms and bonds.
4. Convert the molecular-environment identifiers into a fixed-length binary
   or count fingerprint, typically using hashing.
5. Use the fingerprint as a molecular representation for similarity calculations or machine learning models.


??? note "Example"

    ```python
    from rdkit import Chem
    from rdkit.Chem.rdFingerprintGenerator import GetMorganGenerator
    import numpy as np

    # 1. Create molecule from SMILES
    smiles = "CCO"  # Ethanol
    mol = Chem.MolFromSmiles(smiles)

    if mol is None:
        raise ValueError("Invalid SMILES string")

    # 2. Create Morgan fingerprint generator
    morgan_gen = GetMorganGenerator(radius=2, fpSize=2048)

    # 3. Generate Morgan fingerprint as a bit vector
    morgan_fp = morgan_gen.GetFingerprint(mol)

    # Convert bit vector to NumPy array
    fp_array = np.array(morgan_fp)

    print("Morgan bit fingerprint")
    print("Fingerprint shape:", fp_array.shape)
    print("Number of set bits:", int(fp_array.sum()))

    # 4. Generate Morgan count fingerprint
    count_fp_array = morgan_gen.GetCountFingerprintAsNumPy(mol)

    print("\nMorgan count fingerprint")
    print("Fingerprint shape:", count_fp_array.shape)
    print("Total feature counts:", int(count_fp_array.sum()))
    print("Number of nonzero features:", np.count_nonzero(count_fp_array))
    ```

**Bit and Count Fingerprints**

A bit fingerprint records whether particular molecular environments are present, whereas 
a count fingerprint retains information about how many times those environments occur. 
Bit fingerprints are often convenient for similarity calculations and introductory examples, 
while count fingerprints can preserve additional frequency information that
may be useful for machine learning.

**Important parameters:**

* **Radius:** maximum number of bonds from the central atom. The number in an ECFP name is the diameter, twice the radius. RDKit Morgan fingerprints are ECFP-like.

  * **Radius 1 (ECFP2):** captures environments extending approximately one bond from each atom
  * **Radius 2 (ECFP4):** captures larger local environments and is a commonly used choice
  * **Radius 3 (ECFP6):** represents still broader molecular neighborhoods

* **`fpSize`:** determines the length of the hashed fingerprint vector

  * **1024 bits:** compact and computationally efficient, but more susceptible to hash collisions
  * **2048 bits:** commonly used and provides a good balance between compactness and collision frequency
  * **4096 bits:** offers more positions and can reduce collisions, at the
    cost of increased memory and computational requirements

#### MACCS Keys

MACCS keys are predefined structural fingerprints that represent molecules using a fixed collection 
of 166 numbered keys. Most keys indicate whether a particular substructure, functional group,
or bonding motif is present in the molecule. Because the features are predefined and chemically 
interpretable, MACCS keys are commonly used for molecular similarity searches, clustering, and other 
cheminformatics tasks. RDKit returns a 167-bit vector so that positions 1 through 166 line up
with the public key numbering: index 0 is padding and is never set, and
[key 1 is left undefined](https://rdkit.org/docs/source/rdkit.Chem.MACCSkeys.html). At most
165 of the 167 positions can therefore be set by a molecule.

??? note "Example"

    ```python
    from rdkit import Chem
    from rdkit.Chem import MACCSkeys
    import numpy as np

    # 1. Create molecule
    mol = Chem.MolFromSmiles("CCO")  # Ethanol

    # 2. Generate MACCS fingerprint
    maccs = MACCSkeys.GenMACCSKeys(mol)

    # RDKit returns 167 bits (index 0 unused, key 1 undefined).
    print(f"MACCS keys length: {len(maccs)}")

    # 3. Structural feature interpretation
    # Most keys flag a predefined structural pattern (element types,
    # ring systems, functional groups, connectivity motifs, and so on).
    # Keys 125 and 166 require additional logic beyond SMARTS matching.

    # 4. Convert fingerprint to NumPy array
    maccs_array = np.array(list(maccs.ToBitString()), dtype=int)

    print("\nFingerprint shape:", maccs_array.shape)
    print("Number of active bits:", maccs_array.sum())
    ```

**Advantages**:

- Interpretable: Most keys describe a specific structural feature
- Compact: 167-bit vector in RDKit
- Good for similarity searching

**Limitations**:

- Fixed features: Cannot capture patterns outside the predefined key set
- Less flexible than Morgan fingerprints

#### RDKit Fingerprints

RDKit fingerprints are topological molecular representations that capture structural information 
by examining connected paths and, by default, branched subgraphs within a molecule. They are frequently used in
cheminformatics for tasks such as molecular similarity comparison, clustering, virtual screening, 
and machine learning based on molecular structure.

??? note "Example"

    ```python
    from rdkit import Chem
    from rdkit.Chem import RDKFingerprint
    import numpy as np

    # 1. Create molecule
    mol = Chem.MolFromSmiles("CCO")  # Ethanol

    # 2. Generate RDKit fingerprint
    rdkit_fp = RDKFingerprint(mol, fpSize=2048, maxPath=7)

    # maxPath:
    # Maximum bond path length considered
    # when generating structural patterns

    # 3. Convert to NumPy array
    fp_array = np.array( list(rdkit_fp.ToBitString()), dtype=int)

    print("Fingerprint shape:", fp_array.shape)
    print("Number of active bits:", fp_array.sum())
    ```

#### Atom Pair and Topological Torsion Fingerprints

**Atom pair fingerprints** describe molecules using pairs of atoms together with the 
topological distance between them, measured as the number of bonds along the shortest path. 
The atoms are characterized using properties such as atomic number, connectivity, and 
bonding environment.

**Topological torsion fingerprints** represent sequences of connected atoms along molecular 
paths. By default, RDKit uses paths containing four atoms. Despite the name, these 
fingerprints describe molecular connectivity rather than three-dimensional torsion angles.

Both representations can be generated as count fingerprints or fixed-length bit vectors and 
are useful for molecular similarity analysis and machine learning.

??? note "Example"

    ```python
    from rdkit import Chem
    from rdkit.Chem import rdFingerprintGenerator

    # Create a molecule
    mol = Chem.MolFromSmiles("CCCCO")  # 1-butanol

    # Create fingerprint generators
    atom_pair_generator = rdFingerprintGenerator.GetAtomPairGenerator(fpSize=2048)

    torsion_generator = rdFingerprintGenerator.GetTopologicalTorsionGenerator(fpSize=2048)

    # Generate bit fingerprints
    atom_pairs = atom_pair_generator.GetFingerprint(mol)
    torsions = torsion_generator.GetFingerprint(mol)

    # Display fingerprint information
    print("Atom pair fingerprint length:", len(atom_pairs))
    print("Topological torsion fingerprint length:", len(torsions))

    print("Atom pair bits set:", atom_pairs.GetNumOnBits())
    print("Topological torsion bits set:", torsions.GetNumOnBits())
    ```

#### Comparing Molecules with Fingerprints

Molecular fingerprints can be compared using similarity coefficients that measure the 
overlap between the structural features encoded in two fingerprint vectors. Molecules 
sharing many fingerprint features generally receive higher similarity scores, while 
structurally different molecules tend to produce lower values. The resulting similarity 
depends on both the fingerprint representation and the metric used for comparison.

??? note "Example"

    ```python
    from rdkit import Chem
    from rdkit.Chem import rdFingerprintGenerator
    from rdkit import DataStructs

    # 1. Create molecules
    mol1 = Chem.MolFromSmiles("CCO")        # Ethanol
    mol2 = Chem.MolFromSmiles("CCCO")       # 1-Propanol
    mol3 = Chem.MolFromSmiles("c1ccccc1")   # Benzene

    # 2. Create a Morgan fingerprint generator
    morgan_generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

    # 3. Generate Morgan bit fingerprints
    fp1 = morgan_generator.GetFingerprint(mol1)
    fp2 = morgan_generator.GetFingerprint(mol2)
    fp3 = morgan_generator.GetFingerprint(mol3)

    # 4. Calculate Tanimoto similarities
    sim_12 = DataStructs.TanimotoSimilarity(fp1, fp2)
    sim_13 = DataStructs.TanimotoSimilarity(fp1, fp3)

    print( f"Tanimoto similarity " f"(ethanol, 1-propanol): {sim_12:.3f}")

    print( f"Tanimoto similarity " f"(ethanol, benzene):    {sim_13:.3f}")

    # 5. Compare additional similarity metrics
    dice = DataStructs.DiceSimilarity(fp1, fp2)
    cosine = DataStructs.CosineSimilarity(fp1, fp2)

    print(f"\nDice similarity:   {dice:.3f}")
    print(f"Cosine similarity: {cosine:.3f}")
    ```

The **Tanimoto coefficient** is one of the most commonly used similarity measures 
for binary molecular fingerprints. For two fingerprints $A$ and $B$, it can be written as

$$
T(A,B) = \frac{|A \cap B|} {|A| + |B| - |A \cap B|},
$$

where $|A|$ and $|B|$ represent the numbers of active bits and $|A \cap B|$ represents the 
number of bits shared by both fingerprints.

Similarity values range from $0$ to $1$ for nonempty binary fingerprints, where
values closer to $1$ indicate greater fingerprint similarity.
However, these scores depend on the fingerprint, its parameters, and the
similarity metric; they are not an absolute measure of chemical similarity.

### 2.4 3D Molecular Representations

While fingerprints and connectivity-based molecular graphs primarily describe molecular topology, 
many chemical and physical properties also depend on the three-dimensional arrangement of atoms. 
**3D molecular representations** incorporate geometric information such as atomic coordinates, 
interatomic distances, bond angles, and molecular conformations.

These representations are particularly important for applications in molecular dynamics, molecular 
docking, quantum chemistry, protein-ligand modeling, interatomic potentials, and materials science.

Common types of 3D molecular representations include:

* Cartesian atomic coordinates
* Interatomic distance matrices
* Coulomb matrices
* Local atomic environments
* Molecular conformations or conformer ensembles

Cartesian coordinates provide a direct description of atomic positions in three-dimensional space, 
although the numerical coordinates change when the molecule is translated or rotated. Other representations, 
such as interatomic distances, can provide geometric information that is naturally invariant to 
global rotations and translations. Distances alone also remain unchanged on reflection and cannot distinguish enantiomers.

#### Example: Generating 3D Coordinates with RDKit

??? note "Example"

    ```python
    from rdkit import Chem
    from rdkit.Chem import AllChem

    # 1. Create a molecule from SMILES
    mol = Chem.MolFromSmiles("CCO")  # Ethanol
    if mol is None:
        raise ValueError("Invalid SMILES string")

    # Add explicit hydrogen atoms
    mol = Chem.AddHs(mol)

    # 2. Generate a 3D conformation
    params = AllChem.ETKDGv3()
    params.randomSeed = 42

    conf_id = AllChem.EmbedMolecule(mol, params)

    if conf_id == -1:
        raise RuntimeError("3D conformer generation failed.")

    # 3. Optimize the molecular geometry
    status = AllChem.UFFOptimizeMolecule(mol, confId=conf_id)

    if status == 0:
        print("UFF optimization converged.")
    elif status == 1:
        print("UFF optimization reached the iteration limit.")
    else:
        raise RuntimeError("UFF optimization could not be initialized")

    # 4. Extract atomic coordinates
    conf = mol.GetConformer(conf_id)
    print("\nAtomic coordinates (Å):\n")

    for atom in mol.GetAtoms():

        atom_index = atom.GetIdx()
        pos = conf.GetAtomPosition(atom_index)

        print(
            f"Atom {atom_index:2d} {atom.GetSymbol():2s} -> "
            f"x={pos.x:8.3f}, y={pos.y:8.3f}, z={pos.z:8.3f}"
        )
    ```

The resulting coordinates describe one possible three-dimensional conformation of 
ethanol. For flexible molecules, several conformations may be energetically accessible, 
so a single generated structure does not necessarily represent the complete conformational 
behavior of the molecule.

### 2.5 Protein Representations

Proteins are complex biological macromolecules that can be represented at different levels 
of detail depending on the machine learning task. A protein may be described by its amino 
acid sequence, residue-level features, three-dimensional structure, molecular graph, learned 
embedding, or complete set of atomic coordinates.

The choice of representation strongly influences what information is available to the model. 
Sequence-based representations are useful for tasks such as function prediction, whereas 
three-dimensional and atomistic representations are particularly important for structural 
modeling, molecular dynamics, protein-ligand interactions, and geometry-based machine learning.

Common protein representations include:

* Amino acid sequences
* One-hot encoded residue sequences
* Protein language model embeddings
* Residue contact or distance maps
* Graph-based representations
* Three-dimensional atomic coordinates

#### Example: Loading an Atomistic Protein Structure with ASE

??? note "Example"

    ```python
    from urllib.request import urlretrieve
    from pathlib import Path
    from ase.io import read

    # Get the 3MUF structure
    pdb_id = "3MUF"

    url = f"https://files.rcsb.org/download/{pdb_id}.pdb"
    filename = f"{pdb_id}.pdb"

    # Download the structure only if it is not already available.
    if not Path(filename).exists():
        urlretrieve(url, filename)

    # Read with ASE
    protein = read(filename, format="proteindatabank")
    print("Number of atoms in the PDB model (including any ligands and waters):", len(protein))

    for index, atom in enumerate(protein[:5]):
        x, y, z = atom.position
        print(
            f"Atom {index:2d} {atom.symbol:2s} -> "
            f"x={x:8.3f} y={y:8.3f} z={z:8.3f}"
        )
    ```

This example demonstrates how a protein structure stored in PDB format can be converted into 
an atomistic representation using the [ASE (Atomic Simulation Environment)](https://wiki.fysik.dtu.dk/ase). 
Each atom is described by its chemical element and Cartesian coordinates,

$$
\mathbf{r}_i =
\begin{bmatrix}
x_i \\
y_i \\
z_i
\end{bmatrix},
$$

where $\mathbf{r}_i$ represents the position of atom $i$ in ångströms (Å). Check for missing atoms 
and alternate locations before using a PDB model.

Such coordinate-based representations can serve as the starting point for calculating interatomic 
distances, constructing molecular graphs, performing atomistic simulations, or preparing geometric 
features for machine learning models.

**Coulomb matrix representation**

The Coulomb matrix is a geometry-dependent descriptor originally introduced
for small molecules (Phys. Rev. Lett. 108, 058301, 2012). For nuclear charges
$Z_i$ and atomic positions $\mathbf{r}_i$, its entries are

$$
C_{ij} =
\begin{cases}
\dfrac{1}{2} Z_i^{2.4}, & i=j, \\
\dfrac{Z_i Z_j}{\|\mathbf{r}_i-\mathbf{r}_j\|_2}, & i\neq j.
\end{cases}
$$

The following small fragment demonstrates the calculation. The simple flattened
matrix depends on atom order; sorted eigenvalues remove that dependence but
can discard structural information. The Coulomb matrix also grows quadratically
with atom count and is not a convenient direct representation of a whole protein.
All molecules in a dataset must use consistent distance units and atom-ordering
conventions. The matrix is a structural descriptor, not a complete molecular
electrostatic-energy calculation.

??? note "Advanced: Coulomb matrix and its eigenvalues"

    ```python
    # Coulomb matrix representation for a small protein-like backbone fragment

    import numpy as np
    import matplotlib.pyplot as plt

    # 1. Define a small protein-like fragment
    # For simplicity, we use backbone atoms from two residues:
    # N, CA, C, O, N, CA, C, O
    #
    # In a real protein, these coordinates would usually come
    # from a PDB file. (CA is a carbon, so it appears as "C" below.)

    atom_symbols = np.array([ "N", "C", "C", "O", "N", "C", "C", "O" ])

    coordinates = np.array([  # Illustrative coordinates in Å
        [0.00, 0.00, 0.00],   # N
        [1.45, 0.10, 0.00],   # CA
        [2.10, 1.45, 0.00],   # C
        [1.55, 2.50, 0.00],   # O

        [3.45, 1.40, 0.00],   # N
        [4.20, 2.65, 0.10],   # CA
        [5.65, 2.30, 0.00],   # C
        [6.10, 1.20, 0.00]    # O
    ])

    # Atomic numbers
    atomic_numbers = { "H": 1, "C": 6, "N": 7, "O": 8, "S": 16 }
    Z = np.array([atomic_numbers[symbol] for symbol in atom_symbols])

    # 2. Compute Coulomb matrix
    def coulomb_matrix(Z, coordinates):
        """
        Compute the Coulomb matrix.

        Diagonal terms:
            0.5 * Z_i^2.4

        Off-diagonal terms:
            Z_i * Z_j / distance(i, j)
        """

        n_atoms = len(Z)
        C = np.zeros((n_atoms, n_atoms))

        for i in range(n_atoms):
            for j in range(n_atoms):

                if i == j:
                    C[i, j] = 0.5 * Z[i] ** 2.4

                else:
                    distance = np.linalg.norm(
                        coordinates[i] - coordinates[j]
                    )

                    C[i, j] = Z[i] * Z[j] / distance

        return C

    C = coulomb_matrix(Z, coordinates)

    print("Coulomb matrix shape:", C.shape)
    print("\nCoulomb matrix:")
    print(np.round(C, 2))

    # 3. Convert matrix into a machine learning feature vector
    # One common option is to flatten the matrix.
    # For fixed-size systems, this can be used directly as an ML input.

    feature_vector = C.flatten()
    print("\nFeature vector shape:", feature_vector.shape)

    # 4. Optional: use the sorted eigenvalues as a compact representation
    # The spectrum is invariant to atom ordering, with one value per atom.
    # To batch molecules of different sizes, pad to a common length.

    eigenvalues = np.linalg.eigvalsh(C)
    eigenvalues = np.sort(eigenvalues)[::-1]

    print("\nSorted Coulomb matrix eigenvalues:")
    print(np.round(eigenvalues, 3))

    # 5. Visualize the Coulomb matrix

    plt.figure(figsize=(6, 5))
    plt.imshow(C)
    plt.colorbar(label="Coulomb matrix value")
    plt.xticks( ticks=np.arange(len(atom_symbols)), labels=atom_symbols)
    plt.yticks( ticks=np.arange(len(atom_symbols)), labels=atom_symbols)

    plt.title("Coulomb matrix for a protein-like fragment")
    plt.xlabel("Atom index")
    plt.ylabel("Atom index")

    plt.tight_layout()
    plt.savefig("coulomb.png", dpi=300, bbox_inches="tight")
    plt.show()
    ```

### 2.6 Molecular Descriptors

Molecular descriptors are numerical quantities that summarize different chemical, structural, 
topological, or geometric characteristics of a molecule. They provide fixed numerical features 
that can be used in statistical analysis, similarity studies, and machine learning models.

Descriptor classifications are not always strict, and some descriptors can reasonably belong to 
more than one category. A practical classification includes physicochemical, structural, topological, 
and three-dimensional descriptors.

#### 1. Physicochemical Descriptors

Physicochemical descriptors describe properties related to molecular size, polarity, lipophilicity, 
and intermolecular interactions. Some are calculated directly from molecular composition, whereas 
others are empirical estimates derived from molecular structure.

??? note "Example"

    ```python
    from rdkit import Chem
    from rdkit.Chem import Descriptors, Crippen

    # 1. Create a molecule: aspirin
    mol = Chem.MolFromSmiles( "CC(=O)Oc1ccccc1C(=O)O")

    # 2. Average molecular weight
    mw = Descriptors.MolWt(mol)
    print( f"Molar mass: {mw:.2f} g/mol")

    # 3. Estimated lipophilicity
    # Wildman-Crippen estimate of LogP
    logp = Crippen.MolLogP(mol)
    print( f"LogP: {logp:.2f}")

    # 4. Topological polar surface area
    tpsa = Descriptors.TPSA(mol)
    print( f"TPSA: {tpsa:.2f} Å²")

    # 5. Molar refractivity
    # Wildman-Crippen estimate
    mr = Crippen.MolMR(mol)
    print( f"Molar Refractivity: {mr:.2f}")
    ```

`MolWt` provides the average molecular weight. `MolLogP` estimates the base-10 logarithm of the octanol/water
partition coefficient for the neutral molecule, a measure of lipophilicity. `TPSA` estimates the
molecular polar surface area from topological information and is frequently used when studying 
properties such as permeability. `MolMR` provides an estimate of molar refractivity.

#### 2. Structural Descriptors

Structural descriptors summarize characteristics such as hydrogen-bonding capacity, molecular 
flexibility, ring composition, and carbon hybridization. These descriptors are calculated 
primarily from the molecular connectivity rather than from an explicit three-dimensional conformation.

??? note "Example"

    ```python
    from rdkit import Chem
    from rdkit.Chem import Descriptors

    # 1. Create a molecule: aspirin
    mol = Chem.MolFromSmiles( "CC(=O)Oc1ccccc1C(=O)O")

    # 2. Hydrogen-bond donors and acceptors
    h_donors = Descriptors.NumHDonors(mol)
    h_acceptors = Descriptors.NumHAcceptors(mol)

    print( f"H-Bond Donors: {h_donors}")
    print( f"H-Bond Acceptors: {h_acceptors}")

    # 3. Rotatable bonds
    rot_bonds = Descriptors.NumRotatableBonds( mol)

    print( f"Rotatable Bonds: {rot_bonds}")

    # 4. Ring information
    num_rings = Descriptors.RingCount(mol)
    aromatic_rings = Descriptors.NumAromaticRings( mol)
    print( f"Total Rings: {num_rings}")
    print( f"Aromatic Rings: {aromatic_rings}")

    # 5. Fraction of sp3-hybridized carbon atoms
    frac_sp3 = Descriptors.FractionCSP3(mol)
    print( f"Fraction Csp3: {frac_sp3:.2f}")
    ```

The number of hydrogen-bond donors and acceptors provides information about 
potential intermolecular interactions. Rotatable-bond counts are commonly used 
as a simple measure of molecular flexibility, while ring counts describe cyclic 
structure. `FractionCSP3` represents the fraction of carbon atoms that are $sp^3$ hybridized.


#### 3. Topological Descriptors

Topological descriptors characterize the connectivity and organization of the molecular 
graph without requiring three-dimensional coordinates. They can describe branching, molecular 
complexity, connectivity patterns, and graph structure.

??? note "Example"

    ```python
    from rdkit import Chem
    from rdkit.Chem import GraphDescriptors

    # 1. Create a molecule: aspirin
    mol = Chem.MolFromSmiles( "CC(=O)Oc1ccccc1C(=O)O")

    # 2. Balaban J index
    balaban = GraphDescriptors.BalabanJ( mol)
    print( f"Balaban J Index: {balaban:.3f}")

    # 3. Bertz complexity index
    bertz = GraphDescriptors.BertzCT( mol)

    print( f"Bertz Complexity Index: {bertz:.3f}")

    # 4. Chi connectivity indices
    chi0 = GraphDescriptors.Chi0(mol)
    chi1 = GraphDescriptors.Chi1(mol)

    print( f"Chi0 Index: {chi0:.3f}")
    print( f"Chi1 Index: {chi1:.3f}")
    ```

The **Balaban J index** is a graph-based connectivity descriptor derived from molecular 
distances and connectivity. The **Bertz complexity index** provides a measure of 
molecular structural complexity. **Chi connectivity indices** describe aspects of 
molecular connectivity using atom degrees and graph paths.

#### 4. 3D Descriptors

Three-dimensional descriptors characterize molecular shape and the spatial distribution of 
atoms using an explicit molecular conformation. Unlike purely topological descriptors, their 
values depend on the particular three-dimensional geometry used in the calculation.

For flexible molecules, different conformations may therefore produce different 3D descriptor values.

??? note "Example"

    ```python
    from rdkit import Chem
    from rdkit.Chem import AllChem, Descriptors3D

    # 1. Create a molecule: aspirin
    mol = Chem.MolFromSmiles( "CC(=O)Oc1ccccc1C(=O)O")

    # 2. Add explicit hydrogens
    mol_3d = Chem.AddHs(mol)

    # 3. Generate a 3D conformation
    params = AllChem.ETKDGv3()
    params.randomSeed = 42

    conf_id = AllChem.EmbedMolecule( mol_3d, params)

    if conf_id == -1:
        raise RuntimeError( "3D conformer generation failed.")

    # 4. Optimize the geometry using MMFF94
    if not AllChem.MMFFHasAllMoleculeParams( mol_3d):
        raise RuntimeError( "MMFF parameters are not available " "for all atoms.")

    status = AllChem.MMFFOptimizeMolecule( mol_3d, confId=conf_id)

    if status == 0:
        print("MMFF optimization converged.")
    elif status == 1:
        print( "MMFF optimization did not fully converge.")
    else:
        raise RuntimeError("MMFF force field could not be initialized.")

    # 5. Calculate 3D descriptors
    asphericity = Descriptors3D.Asphericity( mol_3d, confId=conf_id)
    eccentricity = Descriptors3D.Eccentricity( mol_3d, confId=conf_id)
    inertial_shape = ( Descriptors3D.InertialShapeFactor( mol_3d, confId=conf_id))
    radius_of_gyration = ( Descriptors3D.RadiusOfGyration( mol_3d, confId=conf_id))

    # 6. Display results
    print( f"Asphericity: " f"{asphericity:.3f}")
    print( f"Eccentricity: " f"{eccentricity:.3f}")
    print( f"Inertial Shape Factor: " f"{inertial_shape:.3f}")
    print( f"Radius of Gyration: " f"{radius_of_gyration:.3f} Å")
    ```

**Asphericity** describes how strongly a molecular shape deviates from spherical symmetry. 
**Eccentricity** describes molecular elongation based on the principal moments of inertia. 
The **inertial shape factor** is another descriptor derived from those principal moments, 
while the **radius of gyration** measures the overall spatial extent of the molecular structure.

For descriptors of a modeled conformer, document how it was generated and optimized.
For experimental structures, decide whether optimization would change the geometry of interest.

#### Drug-Likeness Metrics

Drug-likeness metrics provide simple quantitative measures of whether a molecule has physicochemical 
and structural characteristics commonly observed among drug-like compounds. These metrics are 
useful for prioritizing molecules during early-stage screening, but they do not directly predict 
biological activity, safety, efficacy, or clinical success.

#### Lipinski's Rule of Five

**Lipinski's Rule of Five** is a widely used heuristic for evaluating whether a small 
molecule has physicochemical properties compatible with oral absorption and permeability.

The conventional criteria are:

* Molecular weight

$$
MW \leq 500\ \mathrm{Da}
$$

* Lipophilicity

$$
\mathrm{cLogP} \leq 5
$$

* Number of hydrogen-bond donors

$$
HBD \leq 5
$$

* Number of hydrogen-bond acceptors

$$
HBA \leq 10
$$

A molecule violating more than one of these criteria may have an increased likelihood 
of poor absorption or permeability. However, the Rule of Five is a guideline rather than 
a strict requirement, and many successful drugs fall outside these limits.

#### QED (Quantitative Estimate of Drug-Likeness)

The **Quantitative Estimate of Drug-Likeness (QED)** combines several molecular 
properties into a continuous score describing how closely a compound resembles the 
physicochemical characteristics commonly observed in drug-like molecules.

The QED calculation includes information such as:

* Molecular weight
* Lipophilicity
* Hydrogen-bond donors
* Hydrogen-bond acceptors
* Polar surface area
* Rotatable bonds
* Aromatic ring count
* Structural alerts

The QED score satisfies

$$
0 \leq \mathrm{QED} \leq 1,
$$

where larger values indicate a more favorable combination of drug-like molecular properties. 
QED should be interpreted as a relative drug-likeness measure rather than as a probability 
that a molecule will become a successful drug.

#### Creating Molecular Feature Vectors

Multiple molecular descriptors can be combined into a numerical feature vector
for use in machine learning. For a molecule $i$, a descriptor vector may be written as

$$
\mathbf{x}_i = [ MW, \mathrm{LogP}, TPSA, HBD, HBA, \ldots ].
$$

Each molecule is therefore represented by a fixed set of numerical properties that 
can be assembled into a feature matrix for statistical analysis or machine learning.

??? note "Example"

    ```python
    import pandas as pd

    from rdkit import Chem
    from rdkit.Chem import ( Descriptors, Crippen, GraphDescriptors, QED)

    def calculate_molecular_descriptors(smiles):
        """
        Calculate a collection of molecular descriptors
        and simple drug-likeness metrics.
        """

        mol = Chem.MolFromSmiles(smiles)

        if mol is None:
            raise ValueError( f"Invalid SMILES: {smiles}")

        # Physicochemical properties
        mw = Descriptors.MolWt(mol)
        logp = Crippen.MolLogP(mol)

        tpsa = Descriptors.TPSA(mol)
        mol_mr = Crippen.MolMR(mol)

        # Hydrogen bonding
        h_donors = Descriptors.NumHDonors(mol)
        h_acceptors = Descriptors.NumHAcceptors(mol)

        # Lipinski Rule-of-Five violations
        lipinski_violations = sum([ mw > 500, logp > 5, h_donors > 5, h_acceptors > 10 ])

        lipinski_pass = ( lipinski_violations <= 1)

        # Construct descriptor dictionary
        descriptors = {

            # Physicochemical descriptors
            "MW": mw, "LogP": logp, "TPSA": tpsa, "MolMR": mol_mr,

            # Structural descriptors
            "NumHDonors": 
                h_donors, 
            "NumHAcceptors": 
                h_acceptors, 
            "NumRotatableBonds": 
                Descriptors.NumRotatableBonds(mol),
            "NumHeteroatoms":
                Descriptors.NumHeteroatoms(mol),
            "NumAromaticRings":
                Descriptors.NumAromaticRings(mol),
            "NumSaturatedRings":
                Descriptors.NumSaturatedRings(mol),
            "NumAliphaticRings":
                Descriptors.NumAliphaticRings(mol),
            "RingCount":
                Descriptors.RingCount(mol),

            # Molecular complexity
            "BertzCT":
                GraphDescriptors.BertzCT(mol),

            "NumBridgeheadAtoms":
                Descriptors.NumBridgeheadAtoms(mol),

            "NumSpiroAtoms":
                Descriptors.NumSpiroAtoms(mol),

            # Surface-area-related descriptors
            "LabuteASA":
                Descriptors.LabuteASA(mol),

            # Partial-charge-weighted VSA bin
            "PEOE_VSA1":
                Descriptors.PEOE_VSA1(mol),

            # Atom counts
            "NumCarbon": sum( atom.GetAtomicNum() == 6 for atom in mol.GetAtoms()),

            "NumNitrogen": sum( atom.GetAtomicNum() == 7 for atom in mol.GetAtoms()),

            "NumOxygen": sum( atom.GetAtomicNum() == 8 for atom in mol.GetAtoms()),

            "NumHalogens": sum( atom.GetAtomicNum() in {9, 17, 35, 53} for atom in mol.GetAtoms()),

            # Carbon saturation
            "FractionCsp3":
                Descriptors.FractionCSP3(mol),

            # Drug-likeness metrics
            "LipinskiViolations":
                lipinski_violations,

            "LipinskiPass":
                lipinski_pass,

            "QED":
                QED.qed(mol)
        }

        return descriptors

    # Example molecules
    molecules = {
        "Ethanol":
            "CCO",

        "Aspirin":
            "CC(=O)Oc1ccccc1C(=O)O",

        "Caffeine":
            "CN1C=NC2=C1C(=O)N(C(=O)N2C)C"
    }

    # Calculate descriptors
    rows = []

    for name, smiles in molecules.items():

        row = { "Molecule": name, "SMILES": smiles }

        row.update( calculate_molecular_descriptors( smiles))

        rows.append(row)

    # Create DataFrame
    df_descriptors = pd.DataFrame(rows)

    print(df_descriptors)

    # Display selected drug-likeness properties
    print(
        "\nDrug-likeness summary:\n"
    )

    print(
        df_descriptors[
            [
                "Molecule",
                "MW",
                "LogP",
                "NumHDonors",
                "NumHAcceptors",
                "LipinskiViolations",
                "LipinskiPass",
                "QED"
            ]
        ]
    )
    ```

In this example, the molecular descriptors form numerical features that can later be supplied to a machine 
learning model. The `LipinskiViolations` variable counts how many of the four Rule-of-Five thresholds 
are exceeded, while `QED` provides a continuous measure of overall drug-likeness.

A molecule can satisfy Lipinski's Rule of Five and still be unsuitable as a drug. These metrics describe 
selected physicochemical characteristics and should therefore be considered screening tools rather than 
definitive measures of pharmaceutical suitability.

### 2.7 Graph Representations

Graph representations describe molecular systems as collections of **nodes** and **edges**.
For small molecules, nodes usually correspond to atoms and edges to chemical bonds. For proteins, 
graphs can instead be constructed at the residue level, where each node represents an amino acid and 
edges describe sequence connectivity, spatial proximity, or other interactions.

Graphs are particularly useful for molecular machine learning because they preserve connectivity 
while allowing chemical and structural information to be associated with individual nodes and edges.

A graph can be written as

$$
G=(V,E),
$$

where $V$ is the set of nodes and $E$ is the set of edges.

#### Graph Structure

For a molecular graph, each atom becomes a node and each chemical bond becomes an edge. 
Additional chemical information can be stored as node and edge attributes.

??? note "Example"

    ```python
    from rdkit import Chem
    import networkx as nx


    def mol_to_graph(smiles):
        """
        Convert a molecule from SMILES
        into a NetworkX graph.
        """

        mol = Chem.MolFromSmiles(smiles)

        if mol is None:
            raise ValueError( f"Invalid SMILES: {smiles}")

        G = nx.Graph()

        # Add atoms as nodes
        for atom in mol.GetAtoms():

            G.add_node(
                atom.GetIdx(),

                atomic_num=atom.GetAtomicNum(),
                symbol=atom.GetSymbol(),

                # Number of explicit neighboring atoms
                degree=atom.GetDegree(),

                formal_charge=atom.GetFormalCharge(),

                # Explicit + implicit hydrogen count
                num_h=atom.GetTotalNumHs(),

                hybridization=str( atom.GetHybridization()),

                is_aromatic=atom.GetIsAromatic()
            )

        # Add chemical bonds as edges
        for bond in mol.GetBonds():

            G.add_edge(
                bond.GetBeginAtomIdx(),
                bond.GetEndAtomIdx(),

                bond_type=str( bond.GetBondType()),

                is_conjugated=
                    bond.GetIsConjugated(),

                is_aromatic=
                    bond.GetIsAromatic(),

                is_in_ring=
                    bond.IsInRing()
            )

        return G

    # Example: ethanol
    G = mol_to_graph("CCO")

    print( "Number of nodes:", G.number_of_nodes())
    print( "Number of edges:", G.number_of_edges())
    print( "\nNode 0 features:")
    print( G.nodes[0])
    print( "\nEdges:")

    for u, v, features in G.edges(data=True):
        print( u, "--", v, features)
    ```

    For ethanol, the graph contains three heavy-atom nodes corresponding to two carbon atoms and one 
    oxygen atom. Because hydrogens are implicit in the SMILES representation, they are not separate 
    graph nodes in this example.

#### Adjacency Matrix Representation

The connectivity of a graph can also be represented using an **adjacency matrix** $A$. For an
unweighted molecular graph,

$$
A_{ij}
=
\begin{cases}
1, & \text{if atoms } i \text{ and } j \text{ are bonded},\\
0, & \text{otherwise}.
\end{cases}
$$

For an undirected molecular graph,

$$
A=A^\mathrm{T}.
$$

A binary adjacency matrix describes connectivity only. Chemical information such as bond order 
should therefore be stored separately as edge features or explicitly incorporated into a weighted 
adjacency matrix.

??? note "Example"

    ```python
    import numpy as np

    from rdkit import Chem
    from rdkit.Chem import rdmolops


    def get_adjacency_matrix( smiles, max_atoms=50):
        """
        Generate a padded binary molecular
        adjacency matrix.
        """

        mol = Chem.MolFromSmiles(smiles)

        if mol is None:
            raise ValueError( f"Invalid SMILES: {smiles}")

        num_atoms = mol.GetNumAtoms()

        if num_atoms > max_atoms:
            raise ValueError( f"Molecule contains " f"{num_atoms} atoms, " f"but max_atoms={max_atoms}")

        # Generate the molecular adjacency matrix
        # useBO=False:
        #   bonded     -> 1
        #   nonbonded  -> 0
        adjacency = rdmolops.GetAdjacencyMatrix( mol, useBO=False)

        # Pad to a fixed matrix size
        padded_adjacency = np.zeros( (max_atoms, max_atoms), dtype=float)

        padded_adjacency[ :num_atoms, :num_atoms ] = adjacency

        return padded_adjacency, num_atoms

    # Example: ethanol
    adjacency, n_atoms = (
        get_adjacency_matrix("CCO")
    )

    print( "Padded adjacency matrix shape:", adjacency.shape)
    print( "Actual number of atoms:", n_atoms)
    print( "\nMolecular adjacency matrix:")
    print( adjacency[ :n_atoms, :n_atoms ])
    ```

    For ethanol, the unpadded connectivity matrix is

    $$
    A=
    \begin{bmatrix}
    0 & 1 & 0\\
    1 & 0 & 1\\
    0 & 1 & 0
    \end{bmatrix}.
    $$

    The first carbon is connected to the second carbon, which is connected to oxygen.

    Self-connections are not chemical bonds and are therefore absent from this matrix. Some 
    graph neural network architectures add self-loops during message passing. Use `n_atoms` to mask the padded rows and columns.

#### Node and Edge Features

Graph topology alone does not contain all of the chemical information required for molecular 
machine learning. Each node and edge can therefore be associated with a numerical feature vector.

For atom $i$, the node feature vector may be written as

$$
\mathbf{x}_i = [ x_{i1}, x_{i2}, \ldots, x_{iF} ],
$$

while a bond between atoms $i$ and $j$ can have an edge feature vector

$$
\mathbf{e}_{ij} = [ e_{ij1}, e_{ij2}, \ldots, e_{ijK} ].
$$

Categorical properties such as hybridization and bond type are generally better 
represented using one-hot encodings or learned embeddings rather than arbitrary 
integer labels, because integer labels can incorrectly imply an ordinal relationship 
between categories.

??? note "Example"

    ```python
    import numpy as np
    from rdkit import Chem

    def get_node_features(atom):
        """
        Create a simple numerical feature
        vector for one atom.
        """

        # One-hot hybridization
        hybridization_types = [
            Chem.rdchem.HybridizationType.SP,
            Chem.rdchem.HybridizationType.SP2,
            Chem.rdchem.HybridizationType.SP3,
        ]

        hybridization = [ int( atom.GetHybridization() == h) for h in hybridization_types ]

        hybridization_other = int( atom.GetHybridization() not in hybridization_types)

        # Construct atom feature vector
        features = [
            atom.GetAtomicNum(),
            atom.GetDegree(),
            atom.GetFormalCharge(),
            atom.GetNumRadicalElectrons(),
            atom.GetTotalNumHs(),
            int(atom.GetIsAromatic()),

            *hybridization,
            hybridization_other
        ]

        return np.array( features, dtype=float)

    def get_edge_features(bond):
        """
        Create a simple numerical feature
        vector for one chemical bond.
        """

        # One-hot bond type
        bond_types = [
            Chem.rdchem.BondType.SINGLE,
            Chem.rdchem.BondType.DOUBLE,
            Chem.rdchem.BondType.TRIPLE,
            Chem.rdchem.BondType.AROMATIC
        ]

        bond_type_features = [
            int( bond.GetBondType() == bond_type)
            for bond_type in bond_types
        ]

        # Construct bond feature vector
        features = [ *bond_type_features, int(bond.GetIsConjugated()), int(bond.IsInRing()) ]

        return np.array( features, dtype=float)

    # Example: ethanol
    mol = Chem.MolFromSmiles("CCO")
    print("Node features:\n")

    for atom in mol.GetAtoms():

        print( f"Atom {atom.GetIdx()} " f"({atom.GetSymbol()}):", get_node_features(atom))

    print("\nEdge features:\n")

    for bond in mol.GetBonds():

        print(
            f"{bond.GetBeginAtomIdx()} - "
            f"{bond.GetEndAtomIdx()}:",
            get_edge_features(bond)
        )
    ```

    This example omits stereochemistry. Depending on the task, molecular graph neural networks (GNNs) may
    include additional node features such as chirality, valence and atomic mass, as
    well as edge features such as double-bond stereochemistry.

#### Protein Graph Representations

Proteins can also be represented as graphs. One common coarse-grained representation
assigns each amino acid residue to a node and uses its $C_\alpha$ atom as the
representative three-dimensional coordinate.

Two different types of relationships are especially useful:

* **Sequence edges** connect residues that are adjacent in the protein sequence.
* **Spatial-contact edges** connect residues whose $C_\alpha$ atoms lie within a chosen
three-dimensional cutoff.

For two residues $i$ and $j$, their $C_\alpha$ distance is

$$
d_{ij} = \left\| \mathbf{r}_i - \mathbf{r}_j \right\|_2.
$$

A simple contact criterion is

$$
(i,j)\in E_{\mathrm{contact}} \quad\text{if}\quad i\ne j \text{ and } d_{ij}\leq r_{\mathrm{cut}}.
$$

A cutoff around 8 Å is often used for illustrative $C_\alpha$ contact graphs, although 
the appropriate definition depends on the scientific problem.

The following example constructs a residue-level graph directly from the $C_\alpha$ atoms of 
chain A in the [3MUF PDB structure](https://www.rcsb.org/structure/3MUF).

??? note "Example"

    ```python
    import numpy as np
    import networkx as nx
    import matplotlib.pyplot as plt

    from pathlib import Path
    from urllib.request import urlretrieve
    from Bio.PDB import PDBParser
    from Bio.PDB.Polypeptide import is_aa

    # 1. Load the PDB structure
    pdb_file = "3MUF.pdb"
    if not Path(pdb_file).exists():
        urlretrieve("https://files.rcsb.org/download/3MUF.pdb", pdb_file)

    parser = PDBParser( QUIET=True)
    structure = parser.get_structure( "3MUF", pdb_file)

    # 2. Select model 0 and protein chain A
    model = structure[0]
    if "A" not in model:
        raise ValueError("Chain A was not found in 3MUF.pdb")
    chain = model["A"]

    # 3. Extract amino-acid residues containing C-alpha
    residues = []

    for residue in chain:

        # Ignore water, ligands, and other
        # non-amino-acid residues
        if not is_aa( residue, standard=True):
            continue

        if "CA" not in residue:
            continue

        ca_atom = residue["CA"]

        residues.append({
            "residue_name":
                residue.get_resname(),

            "residue_number":
                residue.id[1],

            "insertion_code":
                residue.id[2].strip(),

            "ca_coord":
                ca_atom.get_coord().astype(float)
        })


    print( "Number of C-alpha residues:", len(residues))

    # 4. Create the residue graph
    G = nx.Graph()

    # Add one node per residue
    for i, residue in enumerate(residues):

        G.add_node(
            i,

            residue_name=
                residue["residue_name"],

            residue_number=
                residue["residue_number"],

            insertion_code=
                residue["insertion_code"],

            ca_coord=
                residue["ca_coord"]
        )

    # 5. Add sequence-neighbor edges.
    # Consecutive residue numbers are a proxy. Check insertion codes and chain breaks for other structures.
    for i in range( len(residues) - 1):

        if residues[i + 1]["residue_number"] != residues[i]["residue_number"] + 1:
            continue

        coord_i = residues[i][ "ca_coord" ]
        coord_j = residues[i + 1][ "ca_coord" ]
        distance = np.linalg.norm( coord_i - coord_j)

        G.add_edge(
            i, i + 1, distance=distance,
            sequence_neighbor=True, spatial_contact=False
        )

    # 6. Add spatial-contact edges
    distance_cutoff = 8.0

    for i in range(len(residues)):
        for j in range( i + 1, len(residues)):

            coord_i = residues[i][ "ca_coord" ]
            coord_j = residues[j][ "ca_coord" ]

            distance = np.linalg.norm( coord_i - coord_j)

            if distance <= distance_cutoff:

                # Edge may already exist because
                # residues are sequence neighbors.
                if G.has_edge(i, j):

                    G.edges[i, j][ "spatial_contact" ] = True
                    G.edges[i, j][ "distance" ] = distance

                else:

                    G.add_edge(
                        i, j, distance=distance,
                        sequence_neighbor=False, spatial_contact=True
                    )

    # 7. Display graph information
    print("Number of nodes:",G.number_of_nodes())

    print("Number of edges:",G.number_of_edges())

    print("\nFirst five residues:\n")

    for node in list(G.nodes)[:5]:

        data = G.nodes[node]
        print(
            f"Node {node:3d}: {data['residue_name']} "
            f"{data['residue_number']} CA = {data['ca_coord']}"
        )

    print("\nFirst ten edges:\n")

    for u, v, data in list( G.edges(data=True))[:10]:

        print(
            f"{u:3d} -- {v:3d} "
            f"distance="
            f"{data['distance']:.2f} Å "
            f"sequence="
            f"{data['sequence_neighbor']} "
            f"contact="
            f"{data['spatial_contact']}"
        )

    # 8. Visualize the graph using C-alpha x-y coordinates
    positions = { i: residue["ca_coord"][:2] for i, residue in enumerate(residues) }
    plt.figure(figsize=(10, 8))

    nx.draw( G, positions, with_labels=False, node_size=30, width=0.5)
    plt.title("Residue-Level Cα Graph of 3MUF")
    plt.savefig( "graph-protein-3muf.png", dpi=300, bbox_inches="tight")
    plt.show()
    ```


    In this representation, each node corresponds to one observed standard amino acid residue with a $C_\alpha$ atom and stores
    its three-dimensional coordinates. Chain A of 3MUF contributes 160 such residues, so the
    graph has 160 nodes. Sequence-neighbor edges approximate adjacency in
    the primary sequence, while spatial-contact edges introduce information about
    the folded three-dimensional structure.

    The graph therefore combines two different forms of protein information:

    ```text
    Amino-acid sequence
            |
            v
    Adjacent residues
    (i, i+1)
            |
            +--------------------+
                                 |
                                 v
                            Residue graph
                                 ^
                                 |
            +--------------------+
            |
            v
    C-alpha coordinates
            |
            v
    Pairwise distances
            |
            v
    3D contact edges
    (d_ij <= cutoff)   
    ```

    This type of residue-level graph is useful for graph neural networks because it provides 
    a compact representation of protein structure while preserving both local sequence 
    relationships and long-range contacts created by protein folding.


**Advantages of Graph Representations**:

- Represent atoms and chemical bonds directly
- Preserve connectivity independently of how atoms are numbered
- Incorporate local chemical features and, when available, geometric information
- Support graph neural networks with permutation-equivariant node processing

**Limitations**:

- Graph construction and feature design require additional care
- Large molecular systems may require expensive neighbor searches and message passing
- Bond-only graphs omit 3D conformation unless geometric features are added

#### Atomic Cluster Expansion

The **Atomic Cluster Expansion (ACE)** (Phys. Rev. B 99, 014104, 2019) is a systematic representation of 
the local three-dimensional environment surrounding an atom. It describes neighboring atoms using radial 
and angular basis functions and combines these contributions into symmetry-adapted features.

ACE is particularly useful for molecular and atomistic machine learning because it can systematically 
incorporate interactions involving pairs, triplets, and higher-order groups of atoms. Increasing the body 
order and basis resolution provides progressively more detailed information
about the local atomic environment.

For proteins, ACE can be applied to an all-atom representation or to a coarse-grained representation based on 
selected atoms such as the $C_\alpha$ atoms of amino acid residues.

??? info "Advanced: constructing invariant ACE features"

    *Local Atomic Environment*

    For a central atom $i$, the local environment is defined as the set of neighboring atoms lying within 
    a cutoff radius $r_{\mathrm{cut}}$:

    $$
    \mathcal{N}_i = \left\{ j \ne i \; \middle| \; r_{ij} < r_{\mathrm{cut}} \right\}.
    $$

    where

    $$
    r_{ij} = \left| \mathbf{r}_j-\mathbf{r}_i \right|
    $$

    is the distance between atoms $i$ and $j$.

    The relative position vector is

    $$
    \mathbf{r}_{ij}=\mathbf{r}_j-\mathbf{r}_i.
    $$

    Because ACE is constructed from relative atomic positions, a global translation of the 
    molecule does not change the representation.

    *Atomic Density Expansion*

    The local environment is expanded using radial basis functions and spherical harmonics. 
    A one-particle basis function can be written schematically as

    $$
    \phi_{znlm}(\mathbf{r}_{ij}) =
    \delta_{z,z_j} R_{nl}(r_{ij}) Y_l^m(\hat{\mathbf{r}}_{ij}),
    $$

    where $z_j$ represents the chemical species of neighboring atom $j$, $R_{nl}(r)$ is a 
    radial basis function, and $Y_l^m$ is a spherical harmonic describing angular information.

    The contributions from all neighbors are summed to obtain the atomic-density projections

    $$
    A_{znlm}^{(i)} = \sum_{j\in\mathcal{N}_i} \delta_{z,z_j} R_{nl}(r_{ij}) Y_l^m(\hat{\mathbf{r}}_{ij}).
    $$

    These coefficients provide the fundamental building blocks of the Atomic Cluster Expansion.

    *Many-Body Information*

    Products of the density projections introduce higher-order information about groups of 
    neighboring atoms. Schematically,

    $$
    A_{\nu_1}^{(i)} A_{\nu_2}^{(i)} \cdots A_{\nu_p}^{(i)}
    $$

    contains correlations of up to $p$ neighbors, or body order at most $p+1$ including the center. Each $\nu$ collects the basis indices.
    For example, low-order terms primarily describe radial relationships between the central atom 
    and its neighbors, while higher-order terms encode angular and many-body correlations involving 
    several atoms simultaneously.
    This creates a systematic hierarchy:

    ```text
    central atom
        |
        +---- neighbor
        |        |
        |        +------ radial information
        |
        +---- neighbor pair
        |        |
        |        +------ angular information
        |
        +---- larger clusters
                |
                +------ higher-body correlations
    ```

    The complexity of the representation can therefore be increased systematically by including 
    higher body orders.

    *Rotationally Invariant ACE Features*

    The spherical-harmonic components can be coupled so that the final features are invariant 
    under rotation. A rotationally invariant ACE basis function can be written schematically as

    $$
    B_{\alpha}^{(i)} = \sum_{\mathbf{m}} C_{\mathbf{m}}^{\alpha} \prod_{t=1}^{p} A_{z_t n_t l_t m_t}^{(i)},
    $$

    where $C_{\mathbf{m}}^{\alpha}$ represents angular-coupling coefficients.
    The resulting descriptor for atomic environment $i$ is

    $$
    \mathbf{B}_i = \left[ B_1^{(i)}, B_2^{(i)}, \ldots, B_D^{(i)} \right].
    $$

    For invariant ACE descriptors, rotating or translating the entire molecular structure leaves these 
    scalar features unchanged. Permutations of equivalent neighboring atoms
    also do not change the representation.
    ACE can additionally be formulated to generate equivariant vector and tensor features when the 
    predicted quantity must transform under rotation.

    *ACE for Proteins*

    For an atomistic protein structure, each atom can have its own local ACE representation:

    $$
    \mathbf{B}_1, \mathbf{B}_2, \ldots, \mathbf{B}_N.
    $$

    The chemical species channels can distinguish atoms such as carbon, nitrogen, oxygen, sulfur, and 
    hydrogen. These descriptors can then be used as input to machine learning models for atomistic 
    properties or interatomic potentials.
    A simpler coarse-grained protein representation can instead assign one point to each amino acid 
    using its $C_\alpha$ coordinate:

    $$
    \mathbf{r}_i^{C_\alpha} =
    \begin{bmatrix}
    x_i\\
    y_i\\
    z_i
    \end{bmatrix}.
    $$

    Local environments are then constructed from neighboring $C_\alpha$ atoms:

    $$
    \mathcal{N}_i^{C_\alpha} = \left\{ j\ne i \; \middle| \;
    \left\|\mathbf{r}_j^{C_\alpha} - \mathbf{r}_i^{C_\alpha}\right\|
    < r_{\mathrm{cut}} \right\}.
    $$

    This coarse-grained representation captures aspects of local protein geometry but, 
    if only $C_\alpha$ coordinates are used, it does not contain the detailed atomic chemistry 
    of the amino-acid side chains.

#### Example: Low-Order ACE Representation of 3MUF

??? note "Advanced: computing two-body and three-body features for 3MUF"

    The following example illustrates the basic ideas behind ACE using the
    $C_\alpha$ atoms from chain A of `3MUF.pdb`.

    For clarity, the example implements a **small low-order ACE-style invariant basis directly in Python** 
    rather than relying on a specialized ACE potential package. It includes radial two-body information 
    and angular three-body information.

    A smooth cutoff function is first defined as

    $$
    f_{\mathrm{cut}}(r) = \frac{1}{2} \left[ \cos \left( \frac{\pi r}{r_{\mathrm{cut}}} \right) +1 \right],
    $$

    for

    $$
    r < r_{\mathrm{cut}},
    $$

    and zero otherwise.

    Simple radial basis functions are then constructed as

    $$
    R_n(r) = f_{\mathrm{cut}}(r) \left( \frac{r}{r_{\mathrm{cut}}} \right)^n.
    $$

    A low-order radial invariant can be calculated as

    $$
    B_n^{(2)} = \sum_{j\in\mathcal{N}_i} R_n(r_{ij}).
    $$

    Angular information involving the central atom $i$ and two neighbors $j$ and $k$ 
    can be incorporated using Legendre polynomials:

    $$
    B_{nl}^{(3)} = \sum_{j<k;\,j,k\in\mathcal{N}_i}
    R_n(r_{ij}) R_n(r_{ik}) P_l(\cos\theta_{jik}),
    $$

    where

    $$
    \cos\theta_{jik} = \frac{\mathbf{r}_{ij}\cdot\mathbf{r}_{ik}}{r_{ij}r_{ik}}.
    $$

    Because these quantities depend on distances and angles rather than the absolute orientation 
    of the protein, they are invariant to global rotations.

    ```python
    import numpy as np

    from Bio.PDB import PDBParser
    from Bio.PDB.Polypeptide import is_aa

    from numpy.polynomial.legendre import Legendre

    # 1. Download the protein structure once, if necessary
    from pathlib import Path
    from urllib.request import urlretrieve

    pdb_file = Path("3MUF.pdb")
    if not pdb_file.exists():
        urlretrieve("https://files.rcsb.org/download/3MUF.pdb", pdb_file)

    parser = PDBParser(QUIET=True)
    structure = parser.get_structure("3MUF", str(pdb_file))
    model = structure[0]
    chain = model["A"]

    # 2. Extract C-alpha coordinates
    residues = []

    for residue in chain:

        if not is_aa(residue, standard=True):
            continue

        if "CA" not in residue:
            continue

        residues.append({
            "name": residue.get_resname(),
            "number": residue.id[1],
            "coord": residue["CA"].get_coord().astype(float),
        })

    coordinates = np.array([r["coord"] for r in residues])
    if len(coordinates) < 2:
        raise ValueError("Not enough C-alpha atoms in chain A.")

    print("Number of C-alpha atoms:", len(coordinates))

    # 3. Define smooth cutoff function
    def cutoff_function(r, r_cut):

        if r >= r_cut:
            return 0.0

        return 0.5 * (np.cos(np.pi * r / r_cut) + 1.0)

    # 4. Define radial basis
    def radial_basis(r, n, r_cut):
        return cutoff_function(r, r_cut) * (r / r_cut) ** n

    # 5. Calculate low-order ACE-style features
    def calculate_ace_features(
        center_index, coordinates, r_cut=8.0, n_max=4, l_max=3
    ):

        center = coordinates[center_index]
        neighbor_vectors = []

        # Find neighbors
        for j, coord in enumerate(coordinates):

            if j == center_index:
                continue

            vector = coord - center
            distance = np.linalg.norm(vector)

            if distance == 0:
                raise ValueError("Distinct C-alpha sites have identical coordinates.")
            if distance < r_cut:

                neighbor_vectors.append((vector, distance))

        features = []

        # Two-body radial features
        for n in range(n_max):

            value = 0.0

            for _, distance in neighbor_vectors:
                value += radial_basis(distance, n, r_cut)

            features.append(value)

        # Three-body angular features
        for n in range(n_max):

            for l in range(l_max + 1):

                value = 0.0
                P_l = Legendre.basis(l)

                for j in range(len(neighbor_vectors)):
                    vector_j, r_j = neighbor_vectors[j]

                    for k in range(j + 1, len(neighbor_vectors)):
                        vector_k, r_k = neighbor_vectors[k]
                        cos_theta = np.dot(vector_j, vector_k) / (r_j * r_k)

                        # Numerical protection
                        cos_theta = np.clip(cos_theta, -1.0, 1.0)

                        value += (
                            radial_basis(r_j, n, r_cut)
                            * radial_basis(r_k, n, r_cut)
                            * P_l(cos_theta)
                        )

                features.append(value)

        return np.array(features, dtype=float)

    # 6. Calculate ACE-style descriptors
    #    for every C-alpha environment
    ace_features = np.array([
        calculate_ace_features(i, coordinates, r_cut=8.0, n_max=4, l_max=3)
        for i in range(len(coordinates))
    ])

    print("ACE feature matrix shape:", ace_features.shape)

    # 7. Examine one residue environment
    residue_index = min(50, len(residues) - 1)
    residue = residues[residue_index]

    print("\nResidue:", residue["name"], residue["number"])
    print("First 10 ACE-style features:")
    print(ace_features[residue_index, :10])

    # 8. Compare two local environments
    i = 0
    j = residue_index if residue_index > 0 else 1

    descriptor_i = ace_features[i]
    descriptor_j = ace_features[j]

    denominator = np.linalg.norm(descriptor_i) * np.linalg.norm(descriptor_j)
    similarity = (np.dot(descriptor_i, descriptor_j) / denominator
                  if denominator > 0 else float("nan"))

    print("\nResidue 1:", residues[i]["name"], residues[i]["number"])
    print("Residue 2:", residues[j]["name"], residues[j]["number"])

    print("Descriptor similarity:", similarity)
    ```

    The resulting matrix has the form

    $$
    B = \begin{bmatrix}
    \mathbf{B}_1\\
    \mathbf{B}_2\\
    \vdots\\
    \mathbf{B}_N
    \end{bmatrix},
    $$

    where each row represents one $C_\alpha$ environment. With `n_max=4` and `l_max=3` the
    basis has $4+4(3+1)=20$ columns, so chain A of 3MUF gives a $160\times 20$ matrix. Confirm
    that a rigid rotation and translation of `coordinates` leave the matrix unchanged up to
    floating-point roundoff.

    The example combines two levels of structural information. The radial terms 
    describe the distribution of neighboring residues around the central residue, while 
    the angular terms describe the relative arrangement of pairs of neighboring residues.

    Consequently, two residues can have similar ACE descriptors when their surrounding 
    three-dimensional environments have similar geometries, even if they occur
    at different positions in the protein sequence.

#### Smooth Overlap of Atomic Positions

The **Smooth Overlap of Atomic Positions (SOAP)** descriptor
([Bartók, Kondor, and Csányi, Phys. Rev. B **87**, 184115, 2013](https://doi.org/10.1103/PhysRevB.87.184115))
represents the local three-dimensional environment of an atom. Consider two carbon atoms
in a protein backbone. The alpha carbon ($\mathrm{C}_\alpha$) is bonded to a nitrogen
atom, while the carbonyl carbon forms a double bond with oxygen. SOAP can distinguish
these sites using the identities and relative positions of the surrounding atoms.

The cutoff radius $r_{\mathrm{cut}}$ sets the spatial scale of the environment. SOAP
places a Gaussian function at each atomic position and builds a separate density for
each element. Like ACE, it uses radial functions to describe distances and spherical
harmonics to describe directions. Combining pairs of expansion coefficients gives the
**SOAP power spectrum**, a feature vector $\mathbf{p}_i$ that is invariant to rotations,
translations, and permutations of atoms of the same element.

For two atomic environments $i$ and $j$, the **cosine similarity** of their SOAP vectors is

$$
K_{ij} = \frac{\mathbf{p}_i \cdot \mathbf{p}_j}{\lVert \mathbf{p}_i \rVert \, \lVert \mathbf{p}_j \rVert}.
$$

A value close to $1$ indicates similar local environments at the chosen resolution.
For machine learning, we can use each vector to predict an atom-specific property or
average the vectors to obtain a fixed-length representation of a molecule or protein.
Averaging loses information about which atoms occupy particular environments.

??? info "Advanced material — From atomic density to the power spectrum"

    For a central atom $i$, the contribution of atoms of element $Z$ to the local
    density can be written schematically as

    $$
    \rho_i^Z(\mathbf{r}) =
    \sum_{j \in \mathcal{N}_i^Z}
    \exp\left(
    -\frac{\lVert \mathbf{r} - \mathbf{r}_{ij} \rVert^2}{2\sigma^2}
    \right).
    $$

    Here, $\mathcal{N}_i^Z$ denotes the atoms of element $Z$ included in the local
    environment, $\mathbf{r}_{ij} = \mathbf{r}_j - \mathbf{r}_i$, and $\sigma$ is
    the Gaussian width. Expanding this density in radial functions and spherical
    harmonics gives

    $$
    \rho_i^Z(\mathbf{r}) \approx
    \sum_{n,\ell,m} c_{n\ell m}^{i,Z}
    g_{n\ell}(r) Y_{\ell m}(\hat{\mathbf{r}}).
    $$

    In the [DScribe convention](https://singroup.github.io/dscribe/latest/tutorials/descriptors/soap.html),
    each component of the power spectrum is

    $$
    p_{nn'\ell}^{i,ZZ'} =
    \pi \sqrt{\frac{8}{2\ell+1}}
    \sum_{m=-\ell}^{\ell}
    \left(c_{n\ell m}^{i,Z}\right)^*
    c_{n'\ell m}^{i,Z'}.
    $$

    The indices $n$ and $n'$ label radial functions, $\ell$ is the angular degree,
    and $Z$ and $Z'$ label elements. The asterisk denotes complex conjugation.
    Summing over $m$ removes the dependence on the orientation of the coordinate axes
    while retaining information about angles between neighbors.

??? note "Example — Comparing two carbon atoms in 3MUF"

    In chain A of [3MUF](https://www.rcsb.org/structure/3MUF), compare the alpha carbon
    (`CA`) and backbone carbonyl carbon (`C`) of glutamine 2. Then rotate and translate
    the whole structure to check whether the SOAP vectors change. The two selected
    atoms serve as centers. The calculation includes nearby atoms from the full PDB file.

    If needed, install the packages in a Jupyter cell with `%pip install numpy ase dscribe`.

    ```python
    from pathlib import Path
    from urllib.request import urlretrieve

    import numpy as np
    from ase.io import read
    from dscribe.descriptors import SOAP

    # 1. Reuse the local PDB file or download it from the RCSB PDB.
    path = Path("3MUF.pdb")
    if not path.exists():
        urlretrieve("https://files.rcsb.org/download/3MUF.pdb", path)

    atoms = read(path, format="proteindatabank")

    # 2. Select the two carbon atoms by their PDB atom names.
    gln2 = (
        (atoms.arrays["residuenames"] == "GLN")
        & (atoms.arrays["residuenumbers"] == 2)
    )
    names = atoms.arrays["atomtypes"]
    centers = [
        np.flatnonzero(gln2 & (names == name)).item()
        for name in ("CA", "C")
    ]

    # 3. Use the full structure to describe the two selected centers.
    soap = SOAP(
        species=sorted(set(atoms.get_chemical_symbols())),
        periodic=False,
        r_cut=5.0,   # Cutoff radius in angstroms
        sigma=0.5,   # Gaussian width in angstroms
        n_max=6,     # Number of radial basis functions
        l_max=4,     # Maximum angular degree
    )

    # 4. Each row describes one local environment.
    P = soap.create(atoms, centers=centers)
    p_ca, p_c = P
    similarity = np.dot(p_ca, p_c) / (
        np.linalg.norm(p_ca) * np.linalg.norm(p_c)
    )

    print("SOAP matrix shape:", P.shape)
    print(f"Similarity between CA and C: {similarity:.4f}")

    # 5. Rotate by 60 degrees around the z-axis and translate the structure.
    moved = atoms.copy()
    moved.rotate(60, "z", center="COM")
    moved.translate([1.0, 2.0, 3.0])
    P_moved = soap.create(moved, centers=centers)

    print("SOAP vectors unchanged:", np.allclose(P, P_moved))
    ```

    **Expected output** for the complete 3MUF file

    ```text
    SOAP matrix shape: (2, 2325)
    Similarity between CA and C: 0.8604
    SOAP vectors unchanged: True
    ```

    Each row contains 2,325 features. The score of $0.8604$ shows that SOAP
    distinguishes these two carbon sites. Moving the entire structure
    preserves all relative distances and angles, so each vector agrees with its
    original value within numerical precision.

    **Exercise**

    Change `r_cut` from 5.0 to 3.0 Å and rerun the example.
    How does the similarity change? Why does the invariance check still return `True`?


### 2.8 Crystalline Materials and Periodic Representations

Molecular representations usually describe finite collections of atoms, whereas crystals are
characterized by structures that repeat periodically in three dimensions. Predicting material
properties therefore often requires information about chemical composition, atomic positions,
and the arrangement of atoms within the periodic unit cell. Applications include predicting
formation energies, band gaps, elastic properties, and ionic conductivity.

#### Crystal Structures and Periodic Boundary Conditions

A crystal structure can be specified by three lattice vectors $\mathbf{a}_1$, $\mathbf{a}_2$,
and $\mathbf{a}_3$, together with the atomic species and fractional coordinates $\mathbf{s}_i$
of atoms in the unit cell. The corresponding Cartesian coordinates are

$$
\mathbf{r}_i = \mathbf{A}\mathbf{s}_i, \qquad
\mathbf{A} = \begin{bmatrix} \mathbf{a}_1 & \mathbf{a}_2 & \mathbf{a}_3 \end{bmatrix}.
$$

Unlike an isolated molecular graph, a crystal graph must account for neighboring atoms in
periodic images of the unit cell. A displacement between atom $i$ and an image of atom $j$ is

$$
\mathbf{r}_{ij,\mathbf{n}} = \mathbf{r}_j + \mathbf{A}\mathbf{n} - \mathbf{r}_i,
\qquad \mathbf{n} \in \mathbb{Z}^3.
$$

Here, $\mathbf{n}$ identifies a translated unit cell. Periodic neighbor lists use these
displacements to identify atoms within a distance cutoff, including neighbors across cell
boundaries. Crystal graph neural networks can use atomic numbers as node features and
interatomic distances, bond-like connections, or geometric basis functions as edge features.

#### Composition and Structure Descriptors

**Composition-based descriptors** summarize the elements present, their proportions, and
statistics of elemental properties such as atomic mass or electronegativity. They can be
computed even when the crystal structure is unknown. **Structure-based descriptors**
add information about lattice geometry, coordination environments, symmetry, and local
atomic neighborhoods. This distinction matters because two polymorphs can have the same
chemical formula but different crystal structures and physical properties.

Crystal structures are commonly stored in Crystallographic Information Files (`.cif`).
The following example constructs an ideal sodium chloride crystal and examines its
periodic neighbors using `pymatgen`.

??? note "Example"

    ```python
    # Install if necessary: pip install pymatgen
    from pymatgen.core import Lattice, Structure

    # 1. Define a conventional cubic NaCl unit cell (lattice constant in Å).
    lattice = Lattice.cubic(5.64)

    # 2. Fractional positions for the rock-salt structure.
    na_sites = [
        [0.0, 0.0, 0.0],
        [0.0, 0.5, 0.5],
        [0.5, 0.0, 0.5],
        [0.5, 0.5, 0.0],
    ]
    cl_sites = [
        [0.5, 0.5, 0.5],
        [0.5, 0.0, 0.0],
        [0.0, 0.5, 0.0],
        [0.0, 0.0, 0.5],
    ]

    structure = Structure(
        lattice,
        ["Na"] * 4 + ["Cl"] * 4,
        na_sites + cl_sites,
    )

    # 3. Find all neighbors of the first Na site within 3.0 Å.
    #    Periodic images are included automatically.
    neighbors = structure.get_neighbors(structure[0], r=3.0)

    print("Chemical formula:", structure.composition.reduced_formula)
    print("Atoms per unit cell:", len(structure))
    print("Na coordination number:", len(neighbors))

    for neighbor in neighbors:
        print(neighbor.species_string, f"{neighbor.nn_distance:.3f} Å")

    assert len(neighbors) == 6  # Six nearest Cl neighbors in ideal NaCl.
    ```

This example demonstrates why periodicity is essential: some of the six nearest chlorine
neighbors of a sodium ion belong to adjacent unit cells. Each Na–Cl distance is $5.64/2=2.82$ Å. Ignoring
periodic images would undercount the neighbors near cell boundaries.

## 3. Traditional Machine Learning Methods

Classical machine learning remains important for molecular and materials property prediction.
Models such as Decision Trees and Random Forests can perform well with relatively small datasets and carefully
chosen descriptors, and they provide useful baselines for more complex neural networks.

### 3.0 Feature Engineering Principles

**Domain knowledge is key**

- Choose descriptors relevant to the property being predicted
- For aqueous solubility, consider polarity, surface area, and hydrogen-bonding capacity
- For a specific toxicity endpoint, consider reactive functional groups and lipophilicity

**Feature scaling**

Molar mass and hydrogen bond donor count can span very different ranges.
Scaling puts these descriptors on comparable scales while keeping all columns.
The three scalers below are alternatives. Each starts from the original data.

??? note "Example"

    ```python
    from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler
    from sklearn.model_selection import train_test_split
    from sklearn.datasets import make_regression

    # Create a small example dataset with 20 numerical features.
    X, y = make_regression(n_samples=200, n_features=20, random_state=42)

    # Split first to avoid data leakage
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Standardization: zero mean, unit variance
    standard_scaler = StandardScaler()

    X_train_standard = standard_scaler.fit_transform(X_train)
    X_test_standard = standard_scaler.transform(X_test)

    # Min-max scaling maps the training range to [0, 1]. Test values can fall outside it.
    minmax_scaler = MinMaxScaler()

    X_train_minmax = minmax_scaler.fit_transform(X_train)
    X_test_minmax = minmax_scaler.transform(X_test)

    # Robust scaling: uses median and interquartile range
    robust_scaler = RobustScaler()

    X_train_robust = robust_scaler.fit_transform(X_train)
    X_test_robust = robust_scaler.transform(X_test)
    ```

Note that the scaler is always fit on the training set only and then applied to
the test set. Fitting on the full dataset would leak information from the test
set into the model.

**Feature selection**

Feature selection determines which input features (columns) to retain when
building a machine learning model. Suppose we want to predict aqueous solubility.
How can we determine which molecular descriptors are most useful for this task?
Two common approaches to feature selection are **filter methods** and
**wrapper methods**.

??? info "Advanced: Filters and Wrappers"

    **Filter methods** ask questions such as “How strongly does the number of hydrogen
    bond donors correlate with solubility?” A filter screens features independently
    of the prediction model. `SelectKBest` with `f_regression` ranks features by their
    individual linear associations with the target. Scoring each feature separately
    can miss descriptors that are useful only in combination. An unsupervised filter
    such as `VarianceThreshold` uses only the variation in each feature and ignores
    the target.

    **Wrapper methods** ask questions such as “If the model already uses polar surface
    area, does adding the donor count improve its predictions?” A wrapper evaluates
    different feature subsets by repeatedly fitting a chosen model. In the example,
    `SequentialFeatureSelector` starts with no features. At each step, it adds the
    feature that gives the lowest cross-validated mean absolute error. It stops
    when it has selected 10 features. These repeated fits usually make wrappers
    slower than filters.

    **Recursive feature elimination (RFE)** is a wrapper method that uses repeated model fits. It starts
    with all features, removes the least important feature according to the fitted
    model, and refits it. Here, RFE uses a random forest's importance scores to
    choose which feature to drop. The last method, `SelectFromModel`, applies an
    importance threshold to a single fitted forest.

    The example applies each method separately to the same 20 synthetic features.
    Only eight contribute to the target. We rescale one of these eight features
    as if we were converting milligrams to grams. Can a variance filter discard
    a useful feature?

    ??? note "Example"

        ```python
        import numpy as np
        from sklearn.feature_selection import (
            VarianceThreshold,
            SelectKBest,
            f_regression,
            SequentialFeatureSelector,
            RFE,
            SelectFromModel
        )

        from sklearn.ensemble import RandomForestRegressor
        from sklearn.linear_model import LinearRegression
        from sklearn.model_selection import train_test_split
        from sklearn.datasets import make_regression

        # Generate data so that this example runs independently.
        X, y, coef = make_regression(
            n_samples=200, n_features=20, n_informative=8,
            noise=10.0, coef=True, random_state=42
        )

        # Identify the feature with the largest absolute coefficient in the simulation.
        rescaled = np.argmax(np.abs(coef))

        # Split first to avoid data leakage
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

        # Simulate the same change of units in both sets.
        factor = 0.001
        X_train[:, rescaled] *= factor
        X_test[:, rescaled] *= factor

        # Unsupervised filter. Keep features with training variance above 0.01.
        variance_selector = VarianceThreshold(threshold=0.01)

        X_train_high_var = variance_selector.fit_transform(X_train)
        X_test_high_var = variance_selector.transform(X_test)

        # Supervised filter. Keep the 10 features with the highest F-statistics.
        kbest_selector = SelectKBest(score_func=f_regression, k=10)

        X_train_selected = kbest_selector.fit_transform(X_train, y_train)
        X_test_selected = kbest_selector.transform(X_test)

        # Wrapper method. Add one feature at a time using five-fold cross-validation.
        # Maximizing negative MAE minimizes mean absolute error.
        forward_selector = SequentialFeatureSelector(
            estimator=LinearRegression(),
            n_features_to_select=10,
            direction="forward",
            scoring="neg_mean_absolute_error",
            cv=5
        )

        X_train_forward = forward_selector.fit_transform(X_train, y_train)
        X_test_forward = forward_selector.transform(X_test)

        # Recursive elimination. Use importance scores to decide what to remove.
        rfe_model = RandomForestRegressor(n_estimators=100, random_state=42)

        rfe_selector = RFE(estimator=rfe_model, n_features_to_select=10)

        X_train_rfe = rfe_selector.fit_transform(X_train, y_train)
        X_test_rfe = rfe_selector.transform(X_test)

        # Model-based selection. Keep importances at or above the median.
        importance_model = RandomForestRegressor(n_estimators=100, random_state=42)

        importance_model.fit(X_train, y_train)

        # With prefit=True, the estimator is already fitted, so we call
        # transform directly (without fitting the selector again).
        importance_selector = SelectFromModel(
            importance_model, prefit=True, threshold="median"
        )

        X_train_important = importance_selector.transform(X_train)
        X_test_important = importance_selector.transform(X_test)

        # Compare the selected columns with the eight known informative columns.
        print("Informative columns:", np.flatnonzero(coef))
        print("Rescaled column:", rescaled)

        for name, selector in [
            ("Variance filter", variance_selector),
            ("F-test filter", kbest_selector),
            ("Forward selection", forward_selector),
            ("RFE", rfe_selector),
            ("SelectFromModel", importance_selector),
        ]:
            selected = selector.get_support(indices=True)
            recovered = np.count_nonzero(coef[selected])
            print(f"{name}: {selected}")
            print(f"  Informative features retained: {recovered} of 8")
        ```

    **Interpreting the results**

    The variance filter drops the rescaled feature, while the F-test filter keeps it.
    Multiplying a feature by 0.001 divides its variance by one million because
    $\operatorname{Var}(aX) = a^2\operatorname{Var}(X)$. A positive change of scale
    preserves the correlation with the target. Set `factor = 1.0` and rerun the
    example. Which filter changes its selection?

    Forward selection uses linear regression, while RFE uses a random forest.
    These methods can select different columns even when both retain 10 features.
    For real materials, we rarely know which descriptors matter in advance. Compare
    models with and without selection on the same validation folds using a metric
    such as mean absolute error in eV for band gap prediction.

    When feature selection is combined with cross-validation, the selector must be fitted
    separately within each training fold. A scikit-learn `Pipeline` can enforce this and
    prevent information from the validation fold from influencing feature selection.
    For `SelectFromModel` in a pipeline, pass an unfitted estimator and leave
    `prefit=False`. Reserve the test set for the final evaluation.

### 3.1 Decision Trees

A **decision tree** is a supervised machine learning algorithm used for both
classification and regression. It represents a series of decisions in a hierarchical,
tree-like structure. Starting from the **root node**, the dataset is recursively divided
into smaller subsets according to conditions applied to individual features. Each
**internal node** represents a decision, each **branch** represents a possible outcome,
and each **leaf node** provides a final prediction. For example, a decision tree
predicting the band gap of a material might divide samples according to their average
electronegativity or atomic mass.

![Decision trees](images/decision-tree.png)

During training, the algorithm selects features and thresholds that produce increasingly
homogeneous subsets. For regression, predictions are typically obtained by averaging
the target values within each leaf, while classification generally assigns the most
frequent class. Decision trees are easy to interpret and can capture nonlinear
relationships. However, deep trees are prone to overfitting. This limitation motivates
the development of ensemble methods such as **Random Forests**, which combine the
predictions of multiple decision trees to improve generalization.

### 3.2 Random Forests

A **Random Forest** is an ensemble learning method that combines the predictions of many 
decision trees. Instead of relying on a single tree, which can be highly sensitive to variations 
in the training data, a Random Forest introduces randomness during tree construction and combines 
the resulting predictions. This generally produces a model with lower variance and better 
generalization than an individual deep decision tree.

#### How Random Forests Work

Each tree in the forest is typically trained using a **bootstrap sample** of the training dataset. 
Bootstrap sampling draws observations randomly with replacement, meaning that some training samples 
may appear multiple times while others are not selected for a particular tree.

A forest can also introduce randomness when splitting nodes. With `max_features="sqrt"`,
the algorithm initially considers a random subset of features at each split. This
encourages the individual trees to learn somewhat different patterns and reduces the correlation 
between them. In scikit-learn, `RandomForestRegressor` defaults to `max_features=1.0`, which considers all features.

The individual decision trees are usually grown independently and can be relatively deep. Their 
predictions are then combined. For a regression problem containing $M$ trees, the Random Forest prediction 
is the average

$$
\hat{y}(\mathbf{x}) = \frac{1}{M} \sum_{m=1}^{M} T_m(\mathbf{x}),
$$

where $T_m(\mathbf{x})$ is the prediction produced by tree $m$.

For classification, the predictions of the individual trees are combined to determine the final 
class prediction, commonly through aggregated class probabilities or voting.

The main advantage of the ensemble comes from averaging many partially decorrelated trees. A 
single deep decision tree may fit noise or small variations in the training data, whereas 
averaging many different trees tends to reduce these unstable fluctuations.

#### Example: Predicting Experimental Band Gaps of Inorganic Materials

The following example uses the **Matbench experimental band-gap dataset**, which contains 
inorganic compositions together with experimentally measured band gaps. Each chemical 
composition is converted into numerical elemental-property descriptors using the Magpie 
descriptor set provided by Matminer [arxiv:2005.00707].

This dataset contains **compositions, not atomic coordinates or crystal structures**.
Consequently, this model cannot distinguish polymorphs with the same composition.
The random splits below illustrate the workflow. Use the prescribed benchmark folds
for Matbench comparisons. Reserve the test set for the end of the tuning example.

Random Forests do not normally require feature standardization because decision-tree splits 
depend on feature thresholds rather than distances between samples.

??? note "Example"

    ```python
    import numpy as np
    import matplotlib.pyplot as plt

    from pymatgen.core import Composition

    from matminer.datasets import load_dataset
    from matminer.featurizers.composition import ElementProperty

    from sklearn.ensemble import RandomForestRegressor
    from sklearn.model_selection import ( train_test_split, cross_val_score)
    from sklearn.metrics import ( r2_score, mean_squared_error, mean_absolute_error)

    # 1. Load the materials-science dataset
    df = load_dataset( "matbench_expt_gap")
    print(df.head())
    print( "\nNumber of materials:", len(df))

    # 2. Ensure compositions are pymatgen objects
    df["composition"] = df[
        "composition"
    ].apply( lambda x: x if isinstance(x, Composition) else Composition(x))

    # 3. Generate composition-based descriptors
    featurizer = ElementProperty.from_preset("magpie", impute_nan=True)
    featurizer.set_n_jobs(1)  # Increase only within your allocation.

    df = featurizer.featurize_dataframe( df, col_id="composition", ignore_errors=False)

    # Descriptor names
    feature_names = ( featurizer.feature_labels())

    # 4. Construct input features and target
    X = df[feature_names].replace([np.inf, -np.inf], np.nan)

    # Experimental band gap in eV
    y = df["gap expt"]
    valid_rows = X.notna().all(axis=1) & y.notna()
    X = X.loc[valid_rows]
    y = y.loc[valid_rows]
    print( "\nNumber of features:", X.shape[1])

    # 5. Reserve the test set, then set aside validation data for the baseline and importance plots.
    X_dev, X_test, y_dev, y_test = train_test_split(X, y, test_size=0.20, random_state=42)
    X_train, X_val, y_train, y_val = train_test_split(X_dev, y_dev, test_size=0.20, random_state=42)

    # 6. Define the Random Forest model
    rf_reg = RandomForestRegressor(
        n_estimators=200,
        max_depth=None,
        min_samples_split=2,
        min_samples_leaf=1,
        max_features="sqrt",
        bootstrap=True,
        oob_score=True,
        random_state=42,
        n_jobs=1
    )

    # 7. Train the model
    rf_reg.fit( X_train, y_train)

    # 8. Predict the validation data
    y_pred = rf_reg.predict( X_val)

    # 9. Evaluate model performance
    r2 = r2_score( y_val, y_pred)
    mse = mean_squared_error( y_val, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error( y_val, y_pred)

    print( f"\nValidation R²:   {r2:.3f}")
    print( f"Validation MAE:  {mae:.3f} eV")
    print( f"Validation RMSE: {rmse:.3f} eV")
    print( f"OOB R²:    " f"{rf_reg.oob_score_:.3f}")

    # 10. Cross-validation on the training set
    cv_scores = cross_val_score( rf_reg, X_train, y_train, cv=5, scoring="r2", n_jobs=1)
    print( "\nCross-validation R²:")
    print( f"{cv_scores.mean():.3f} " f"± {cv_scores.std():.3f}")

    # 11. Impurity-based feature importance
    importances = ( rf_reg.feature_importances_)
    indices = np.argsort( importances)[::-1]

    print( "\nTop 10 features:")

    for rank, idx in enumerate( indices[:10], start=1):

        print( f"{rank:2d}. " f"{feature_names[idx]}: " f"{importances[idx]:.4f}")

    # 12. Visualize the 10 most important features
    top_indices = indices[:10]
    top_names = [ feature_names[i] for i in top_indices ]
    top_importances = importances[ top_indices ]

    plt.figure( figsize=(10, 6))
    plt.barh( range(len(top_names)), top_importances)
    plt.yticks( range(len(top_names)), top_names)
    plt.gca().invert_yaxis()
    plt.xlabel( "Impurity-Based Importance")
    plt.title( "Random Forest Feature Importance")
    plt.tight_layout()
    plt.savefig( "random-forest-materials.png", dpi=300, bbox_inches="tight")
    plt.show()

    # Compare experimental and predicted band gaps
    comparison = df.loc[X_val.index, ["composition", "gap expt"]].copy()
    comparison["Predicted gap (eV)"] = y_pred
    comparison["Absolute error (eV)"] = np.abs(y_val - y_pred)
    print(comparison.head(10))
    ```

In this example, each material is initially represented by its chemical composition. 
The dataset holds 4604 compositions with measured band gaps, and the Magpie featurizer
transforms each composition into 132 numerical descriptors containing statistics
(minimum, maximum, mean, range, and so on) of elemental properties such as atomic number,
atomic mass, and electronegativity. The Random Forest then learns relationships between these 
composition-derived descriptors and the experimental band gap.

Because the target is continuous,

$$
y = E_{\mathrm{gap}},
$$

this is a regression task. To test generalization to new compositions, check that equivalent
formulas stay in the same partition, for example by grouping on the reduced formula.

#### Out-of-Bag Estimation

Bootstrap sampling also provides a convenient internal estimate of model performance. 
When a bootstrap sample containing $N$ draws is constructed from $N$ training 
observations, some samples are not selected for that particular tree. The
expected fraction excluded is $(1-1/N)^N$, about 36.8% for large $N$. These are **out-of-bag (OOB) samples**.

These observations can be passed through trees for which they were not included during 
training, providing an internal estimate of predictive performance without
creating an additional validation subset.

In scikit-learn, OOB estimation can be enabled using

```python
print(rf_reg.get_params()["oob_score"])  # Check the setting used in the band-gap example.
```

After fitting, inspect the OOB score (here $R^2$) with

```python
rf_reg.oob_score_
```

OOB evaluation is useful, but it does not replace a final independent test set when 
an unbiased final performance estimate is required.

#### Feature Importance

Random Forests provide an impurity-based feature importance through

```python
rf_reg.feature_importances_
```

This quantity measures how much each feature contributes, on average, to reducing the 
splitting criterion across the trees in the forest. For regression, this is commonly related 
to reductions in squared-error impurity.

Although fast and convenient, impurity-based feature importance can be misleading, 
particularly when features differ substantially in cardinality or when several
variables are strongly correlated.

**Permutation importance** provides an alternative approach. After the model has been 
trained, one feature is randomly shuffled while all other features remain unchanged. If model 
performance decreases substantially, the model was relying strongly on that feature.

??? note "Example using the fitted Matbench forest above"

    ```python
    import numpy as np

    from sklearn.inspection import (
        permutation_importance
    )

    # Calculate permutation importance
    # using the validation set, keeping the final test set untouched
    result = permutation_importance(
        rf_reg, X_val, y_val, scoring="r2",
        n_repeats=5, random_state=42, n_jobs=1
    )

    # Rank features
    indices = np.argsort( result.importances_mean)[::-1]

    print( "Top permutation importances:\n")

    for rank, idx in enumerate( indices[:10], start=1):

        print(
            f"{rank:2d}. "
            f"{feature_names[idx]}: "
            f"{result.importances_mean[idx]:.4f} "
            f"± "
            f"{result.importances_std[idx]:.4f}"
        )
    ```

Permutation importance measures the importance of a feature for the 
**specific trained model and evaluation dataset**. It should therefore not 
be interpreted as proof that a descriptor has a direct causal influence on 
the material property.

#### Advantages

Random Forests can capture nonlinear relationships and interactions between multiple 
descriptors without requiring an explicit mathematical form for those relationships. 
They generally require little preprocessing, and numerical features do not need to be 
standardized before training. Combining many decision trees usually provides substantially 
more stable predictions than using a single unrestricted decision tree.

Random Forests can also work effectively with mixtures of informative and weakly 
informative variables and provide several approaches for investigating feature importance. 
Their parallel tree structure makes training and prediction suitable for multicore computation.

#### Limitations

Random Forests can become computationally and memory intensive when very large numbers of 
trees, samples, or descriptors are used. Their predictions are also less directly interpretable 
than those of a single decision tree because the final result combines many individual models.

A particularly important limitation for scientific applications is **extrapolation**. 
Decision-tree predictions are constructed from target values observed in regions of the 
training data, so Random Forests generally perform poorly when asked to predict behavior 
far outside the domain represented during training.

Feature importance must also be interpreted carefully. Correlated materials descriptors may 
contain overlapping information, making the importance assigned to any
individual variable difficult to interpret.

#### Hyperparameter Tuning

The behavior of a Random Forest is controlled by several important hyperparameters. `n_estimators` 
specifies the number of trees in the ensemble. `max_depth`, `min_samples_split`, and `min_samples_leaf` 
control tree complexity, while `max_features` determines how many descriptors can be considered 
when searching for a split. These parameters influence the balance between model flexibility, variance, 
computational cost, and generalization.

Rather than selecting these values manually, they can be explored systematically using cross-validation.
The earlier baseline score and feature-importance plots are illustrative.
For a rigorous study, perform all tuning and model selection using training
data and cross-validation, then evaluate the selected model on the test set
**only once**. Repeatedly consulting test results can bias model selection.

??? note "Advanced: tune the Matbench forest after running the band-gap example"

    ```python
    from sklearn.ensemble import ( RandomForestRegressor)
    from sklearn.model_selection import ( RandomizedSearchCV)

    # Hyperparameter search space
    param_dist = {
        "n_estimators": [100,200,500],
        "max_depth": [10,20,30,None],
        "min_samples_split": [2,5,10],
        "min_samples_leaf": [1,2,4],
        "max_features": ["sqrt","log2",0.5,1.0]
    }

    # Define randomized search
    random_search = RandomizedSearchCV(
        estimator=RandomForestRegressor( random_state=42, n_jobs=1),
        param_distributions=param_dist,
        n_iter=10, cv=3, scoring="r2", random_state=42, n_jobs=1)

    # Use the development partition, including the earlier validation rows.
    random_search.fit(X_dev, y_dev)

    print( "Best parameters:")
    print( random_search.best_params_)
    print( "\nBest cross-validation R²:")
    print( f"{random_search.best_score_:.3f}")

    # Evaluate the optimized model
    # on the untouched test set
    best_model = ( random_search.best_estimator_)

    y_pred_best = best_model.predict( X_test)

    test_r2 = r2_score( y_test, y_pred_best)

    print( f"\nOptimized test R²: " f"{test_r2:.3f}")
    ```

The search uses cross-validation on the development data. The selected model is automatically refitted on all of those data.
The final test score is an independent generalization estimate only if the
test data have not influenced earlier modeling decisions.

### 3.3 Model Evaluation Metrics

#### Regression Metrics

For $n$ samples with true values $y_i$ and predictions $\hat{y}_i$, the most common
regression metrics are defined as follows.

The mean absolute error (MAE) is the average absolute deviation, in the same units
as the target:

$$
\mathrm{MAE} = \frac{1}{n} \sum_{i=1}^{n} \left| y_i - \hat{y}_i \right|
$$

The root mean squared error (RMSE) also has the units of the target, but penalizes
large errors more heavily because of the square:

$$
\mathrm{RMSE} = \sqrt{\frac{1}{n} \sum_{i=1}^{n} \left( y_i - \hat{y}_i \right)^2}
$$

For nonconstant targets, $R^2$ measures the relative reduction in squared error
compared with a constant prediction equal to the evaluation-set mean $\bar{y}$.

$$
R^2 = 1 - \frac{\sum_{i=1}^{n} \left( y_i - \hat{y}_i \right)^2}{\sum_{i=1}^{n} \left( y_i - \bar{y} \right)^2}
$$

An $R^2$ of 1 indicates perfect predictions, while $R^2 = 0$ corresponds to a model
no better than predicting the mean. Note that $R^2$ can be negative when the model
performs worse than this baseline.

??? note "Example"

    ```python
    import numpy as np
    from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

    # Illustrative measured and predicted values (e.g., band gaps in eV).
    y_true = np.array([1.0, 2.0, 2.5, 3.5])
    y_pred = np.array([1.2, 1.8, 2.8, 3.2])

    # Mean Absolute Error
    mae = mean_absolute_error(y_true, y_pred)
    print(f"MAE: {mae:.3f}")

    # Root Mean Squared Error
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    print(f"RMSE: {rmse:.3f}")

    # R² Score
    r2 = r2_score(y_true, y_pred)
    print(f"R²: {r2:.3f}")
    ```

#### Classification Metrics

Some molecular properties are expressed as categories rather than continuous
values, such as whether a compound inhibits an enzyme at a specified assay
threshold. For binary classification, a confusion matrix counts true positives
(TP), true negatives (TN), false positives (FP), and false negatives (FN).
Useful metrics include

$$
\mathrm{Accuracy} = \frac{TP+TN}{TP+TN+FP+FN}, \qquad
\mathrm{Precision} = \frac{TP}{TP+FP},
$$

$$
\mathrm{Recall} = \frac{TP}{TP+FN}, \qquad
F_1 = 2\frac{\mathrm{Precision}\,\mathrm{Recall}}
{\mathrm{Precision}+\mathrm{Recall}}.
$$

Precision measures the fraction of predicted positive cases that are correct, whereas recall
measures the fraction of actual positive cases detected. Accuracy alone can be
misleading for highly imbalanced datasets. The choice of metric should account
for the scientific consequences of false positives and false negatives.

??? note "Example"

    ```python
    from sklearn.metrics import (
        confusion_matrix, accuracy_score, precision_score,
        recall_score, f1_score,
    )

    # 1 indicates an active compound; 0 indicates an inactive compound.
    y_true = [1, 0, 1, 0, 1, 0, 0, 0]
    y_pred = [1, 0, 0, 0, 1, 1, 0, 0]

    print("Confusion matrix (active first):\n", confusion_matrix(y_true, y_pred, labels=[1, 0]))
    print(f"Accuracy:  {accuracy_score(y_true, y_pred):.3f}")
    print(f"Precision: {precision_score(y_true, y_pred):.3f}")
    print(f"Recall:    {recall_score(y_true, y_pred):.3f}")
    print(f"F1 score:  {f1_score(y_true, y_pred):.3f}")
    ```

### 3.4 Quantitative Structure–Activity and Structure–Property Relationships

**Quantitative Structure–Activity Relationship (QSAR)** modeling aims to establish mathematical 
relationships between molecular structure and a measured biological activity. For a physicochemical
property such as solubility, the term **quantitative structure–property relationship (QSPR)** is more precise.
Both approaches use numerical representations such as molecular descriptors or fingerprints for regression or classification.

Traditional QSAR models commonly rely on engineered molecular features, although the predictive 
algorithm itself may range from simple linear regression to methods such as support vector 
machines, Random Forests, or neural networks.

Typical QSAR and QSPR applications include

* prediction of biological activity,
* toxicity assessment,
* aqueous solubility prediction,
* binding affinity estimation,
* environmental fate and risk assessment.

A typical QSAR or QSPR workflow includes three main stages.

1. Convert each molecule into numerical descriptors or fingerprints.
2. Assemble these molecular features into a feature matrix.
3. Train a regression or classification model to predict the target activity or property.

For a dataset containing $N$ molecules and $F$ molecular descriptors, the input matrix 
can be written as

$$
X =
\begin{bmatrix}
x_{11} & x_{12} & \cdots & x_{1F}\\
x_{21} & x_{22} & \cdots & x_{2F}\\
\vdots & \vdots & \ddots & \vdots\\
x_{N1} & x_{N2} & \cdots & x_{NF}
\end{bmatrix},
$$

where each row represents one molecule and each column corresponds to a molecular descriptor.

For a regression problem, the model learns a mapping

$$
\hat{y} = f(\mathbf{x}),
$$

where $\mathbf{x}$ is the molecular feature vector and $\hat{y}$ is the predicted molecular property.

#### Example: QSPR Model for Aqueous Solubility

The following example uses the **Delaney ESOL dataset**, which contains molecular 
structures represented as SMILES strings together with experimentally measured aqueous solubilities.

RDKit is used to calculate a small set of molecular descriptors, and a Random Forest 
regression model is trained to predict the measured logarithmic solubility.

??? note "Example"

    ```python
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt

    from rdkit import Chem
    from rdkit.Chem import Descriptors, Crippen

    from sklearn.ensemble import RandomForestRegressor
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import ( mean_absolute_error, mean_squared_error, r2_score)

    # 1. Load the Delaney ESOL dataset
    url = (
        "https://deepchemdata.s3-us-west-1.amazonaws.com/"
        "datasets/delaney-processed.csv"
    )

    df = pd.read_csv(url)
    print(df.head())
    print( "\nNumber of molecules:", len(df))

    # 2. Calculate molecular descriptors
    def calculate_descriptors(smiles):
        """
        Calculate a small set of molecular descriptors
        from a SMILES string.
        """

        mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) and smiles.strip() else None

        if mol is None:
            return {}  # Keep a row of missing descriptors so the target stays aligned.

        return {
            "MW":
                Descriptors.MolWt(mol),

            "LogP":
                Crippen.MolLogP(mol),

            "TPSA":
                Descriptors.TPSA(mol),

            "HBD":
                Descriptors.NumHDonors(mol),

            "HBA":
                Descriptors.NumHAcceptors(mol),

            "RotatableBonds":
                Descriptors.NumRotatableBonds(mol),

            "RingCount":
                Descriptors.RingCount(mol),

            "FractionCSP3":
                Descriptors.FractionCSP3(mol)
        }

    descriptor_rows = [ calculate_descriptors(smiles) for smiles in df["smiles"] ]

    X = pd.DataFrame( descriptor_rows)

    # 3. Define the target property
    y = df[ "measured log solubility in mols per litre" ]

    # Remove invalid rows if necessary
    valid_rows = np.isfinite(X).all(axis=1) & np.isfinite(y)
    X = X.loc[valid_rows].reset_index( drop=True)
    y = y.loc[valid_rows].reset_index( drop=True)

    print( "\nDescriptor matrix shape:", X.shape)

    # 4. Split into training and test sets
    X_train, X_test, y_train, y_test = (
        train_test_split(X,y,test_size=0.20,random_state=42)
    )

    # 5. Define the QSPR regression model
    model = RandomForestRegressor( n_estimators=300, random_state=42, n_jobs=1)

    # 6. Train the model
    model.fit( X_train, y_train)

    # 7. Predict solubility for the test molecules
    y_pred = model.predict( X_test)

    # 8. Evaluate predictive performance
    mae = mean_absolute_error( y_test, y_pred)
    mse = mean_squared_error( y_test, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score( y_test, y_pred)

    print(f"\nTest MAE:  {mae:.3f}")
    print(f"Test RMSE: {rmse:.3f}")
    print(f"Test R²:   {r2:.3f}")

    # 9. Compare predicted and experimental values
    plt.figure( figsize=(7, 6))
    plt.scatter( y_test, y_pred, alpha=0.7)

    # Ideal prediction line
    minimum = min( y_test.min(), y_pred.min())
    maximum = max( y_test.max(), y_pred.max())

    plt.plot( [minimum, maximum], [minimum, maximum], linestyle="--")
    plt.xlabel("Experimental Log Solubility")
    plt.ylabel("Predicted Log Solubility")
    plt.title("QSPR Prediction of Aqueous Solubility")
    plt.tight_layout()
    plt.savefig( "qspr-solubility.png", dpi=300, bbox_inches="tight")
    plt.show()
    ```

In this example, each molecule is converted from its SMILES representation into a 
descriptor vector containing molecular weight, lipophilicity, polar surface area, 
hydrogen-bonding properties, molecular flexibility, ring count, and carbon saturation.

For example,

$$
\mathbf{x}_i = [MW,LogP,TPSA,HBD,HBA, N_{\mathrm{rot}}, N_{\mathrm{rings}}, f_{sp^3} ].
$$

The Random Forest learns a relationship between these molecular descriptors 
and the experimentally measured logarithmic aqueous solubility.

The target variable is

$$
y = \log_{10} \left( S_{\mathrm{mol/L}} \right),
$$

where $S_{\mathrm{mol/L}}$ represents aqueous solubility in moles per liter.
Model performance is evaluated using several regression metrics:
**Mean Absolute Error (MAE)**, **Root Mean Squared Error (RMSE)**, or the coefficient of determination $R^2$. 

This example illustrates the central QSPR workflow:

```text
SMILES
   |
   v
Molecular descriptors
   |
   v
Feature matrix
   |
   v
QSPR regression model
   |
   v
Predicted molecular property
```

In practical QSPR studies, additional steps are usually required, including descriptor selection, 
cross-validation, hyperparameter optimization, applicability-domain analysis, and careful selection 
of training and test compounds. Scaffold-based splitting can also provide a more demanding 
evaluation when the objective is to predict properties for structurally novel molecules.

## 4. Working with Chemical Databases

### 4.1 Public Databases

#### PubChem

??? note "Example"

    ```python
    import pubchempy as pcp

    # 1. Search compound by name
    results = pcp.get_compounds( "aspirin", "name")

    if len(results) == 0:
        raise ValueError("No compound found")

    compound = results[0]

    # 2. Display basic information
    print("Compound Information\n")
    print(f"IUPAC Name:        {compound.iupac_name}")
    print(f"SMILES:            {compound.smiles}")
    print(f"Molecular Formula: {compound.molecular_formula}")
    print(f"Molecular Weight:  {compound.molecular_weight}")

    # 3. Retrieve selected properties
    # Look up by CID to reuse the compound we already found
    # (avoids a second name search).
    properties = pcp.get_properties(
        ["MolecularWeight", "XLogP", "TPSA", "Complexity"],
        compound.cid, "cid"
    )

    # 4. Display properties
    print("\nSelected Properties\n")

    for key, value in properties[0].items():
        print(f"{key}: {value}")
    ```

#### ChEMBL

??? note "Example"

    ```python
    # ChEMBL example:
    # Look up aspirin and retrieve related bioactivity data

    import pandas as pd
    from chembl_webresource_client.new_client import new_client

    # 1. Find the specific aspirin record by its stable ChEMBL identifier.
    molecule = new_client.molecule
    results = molecule.filter(molecule_chembl_id="CHEMBL25")

    if not results:
        raise ValueError("No molecule found")

    aspirin = results[0]

    print("Molecule information")
    print("ChEMBL ID:", aspirin["molecule_chembl_id"])
    print("Preferred name:", aspirin["pref_name"])
    properties = aspirin.get("molecule_properties") or {}
    print("Molecular formula:", properties.get("full_molformula"))
    print("Molecular weight:", properties.get("full_mwt"))

    # 2. Retrieve bioactivity data for aspirin
    activity = new_client.activity

    activities = activity.filter(
        molecule_chembl_id=aspirin["molecule_chembl_id"]
    ).only("target_chembl_id", "target_pref_name", "standard_type", "standard_relation", "standard_value", "standard_units")

    # Convert first 10 records to DataFrame
    df = pd.DataFrame(list(activities[:10]))

    print("\nBioactivity data (check assay, target, relation and units before comparing values)")
    print(df)
    ```

### 4.2 Data Preprocessing

#### Molecular Standardization

For a parent-molecule model, one option is to remove selected counterions and return canonical SMILES.
Note that `SaltRemover` only strips a predefined list of common salts: it does not
neutralize charges or normalize functional groups, so an isolated acetate anion or a
zwitterion may still carry formal charges.

??? note "Example"

    ```python
    from rdkit import Chem
    from rdkit.Chem import SaltRemover

    def standardize_molecule(smiles):
        """Remove salts and return canonical SMILES."""

        mol = Chem.MolFromSmiles(smiles)

        if mol is None:
            return None

        # Remove common salts or counterions
        remover = SaltRemover.SaltRemover()
        mol = remover.StripMol(mol, dontRemoveEverything=True)

        # Return canonical SMILES
        canonical_smiles = Chem.MolToSmiles(mol)

        return canonical_smiles

    # Example molecules
    smiles_list = [
        "CC(=O)[O-].[Na+]",  # Sodium acetate
        "CCO",               # Ethanol
        "[NH3+]CC(=O)[O-]"  # Glycine zwitterion
    ]

    standardized = [ standardize_molecule(smiles) for smiles in smiles_list ]
    print(standardized)
    ```

For a more configurable workflow, RDKit's `rdMolStandardize` module supports
fragment selection, functional-group normalization, and charge neutralization.
The appropriate standardization rules depend on the measured property: removing
counterions or changing protonation states can erase chemically relevant information.
Document the rules and apply them consistently to all dataset partitions.

??? note "Example"

    ```python
    from rdkit import Chem
    from rdkit.Chem.MolStandardize import rdMolStandardize

    def standardize(smiles):
        """Normalize, keep the largest fragment, and neutralize charges."""

        mol = Chem.MolFromSmiles(smiles)

        if mol is None:
            return None

        # 1. Normalize functional groups and charge representations
        normalizer = rdMolStandardize.Normalizer()
        mol = normalizer.normalize(mol)

        # 2. Keep the largest fragment. Check that it is the species of interest.
        fragment_chooser = rdMolStandardize.LargestFragmentChooser()
        mol = fragment_chooser.choose(mol)

        # 3. Neutralize charges where chemically reasonable
        uncharger = rdMolStandardize.Uncharger()
        mol = uncharger.uncharge(mol)

        return Chem.MolToSmiles(mol)

    smiles_list = [
        "CC(=O)[O-].[Na+]",  # Sodium acetate -> acetic acid
        "CCO",               # Ethanol
        "[NH3+]CC(=O)[O-]"  # Glycine represented in a formally neutral form after uncharging
    ]

    print([standardize(smiles) for smiles in smiles_list])
    ```

#### Removing Duplicates

Databases frequently contain the same compound under several different SMILES
strings. An InChIKey provides a standardized molecular identifier that can help
identify duplicates. First decide how salts, stereoisomers, protonation states,
and experimental replicates should be treated. If duplicate records have different
measurements, investigate or aggregate them rather than silently discarding labels.

??? note "Example"

    ```python
    from rdkit import Chem

    def deduplicate(smiles_list):
        """Return unique molecules, identified by InChIKey."""

        seen = set()
        unique = []

        for smiles in smiles_list:
            mol = Chem.MolFromSmiles(smiles)

            if mol is None:
                continue

            inchikey = Chem.MolToInchiKey(mol)

            if inchikey not in seen:
                seen.add(inchikey)
                unique.append(smiles)

        return unique

    # "CCO", "OCC", and "C(O)C" all represent ethanol
    smiles_list = ["CCO", "OCC", "C(O)C", "c1ccccc1"]

    print(deduplicate(smiles_list))
    # -> ['CCO', 'c1ccccc1']
    ```

#### Train/Test Splitting

In a supervised learning workflow, the **training set** is used to fit model
parameters. A **validation set**, or cross-validation folds drawn from the
training set, is used for model comparison and hyperparameter tuning. The
**test set** is reserved for an independent evaluation after those decisions
have been made. A fixed random seed makes a split reproducible, but a single
split does not eliminate sampling uncertainty.

Split molecules before fitting any data-dependent preprocessing or feature selection.
A random split evaluates performance on samples drawn from a similar distribution,
while a scaffold-based split groups molecules by Bemis–Murcko ring frameworks.
The latter probes generalization to unseen scaffolds, but scaffold grouping is
not always appropriate for every prediction task.

??? note "Example"

    ```python
    from rdkit import Chem
    from rdkit.Chem.Scaffolds import MurckoScaffold
    from sklearn.model_selection import GroupShuffleSplit

    def scaffold_split(smiles_list, test_size=0.2, random_state=42):
        """Return molecule indices from a scaffold-grouped split."""
        scaffolds = []

        for smiles in smiles_list:
            mol = Chem.MolFromSmiles(smiles)

            if mol is None:
                raise ValueError(f"Invalid SMILES string: {smiles}")

            scaffold = MurckoScaffold.MurckoScaffoldSmiles(
                mol=mol, includeChirality=False
            )
            scaffolds.append(scaffold)

        if len(set(scaffolds)) < 2:
            raise ValueError("At least two distinct scaffolds are required.")

        # Groups cannot appear in both partitions.
        splitter = GroupShuffleSplit(
            n_splits=1, test_size=test_size, random_state=random_state
        )
        train_idx, test_idx = next(
            splitter.split(smiles_list, groups=scaffolds)
        )
        return train_idx, test_idx

    # Demonstrate the split on four scaffold families.
    smiles_example = [
        "Cc1ccccc1", "Oc1ccccc1", "c1ccncc1", "Cc1ccncc1",
        "C1CCCCC1", "OC1CCCCC1", "c1ccsc1", "Cc1ccsc1",
    ]
    train_idx, test_idx = scaffold_split(smiles_example, test_size=0.25)
    print("Training molecules:", [smiles_example[i] for i in train_idx])
    print("Test molecules:", [smiles_example[i] for i in test_idx])
    ```

`GroupShuffleSplit` selects scaffold groups rather than individual molecules, so
the actual fraction of molecules in the test set can differ from `test_size`.
Ring-free molecules share the empty Murcko scaffold and consequently form one group.

## 5. Practical Example: Solubility Prediction

This example ties together the descriptors, models, and evaluation metrics from the
previous sections in a complete workflow. The task is aqueous solubility prediction on
the processed ESOL (Delaney) dataset, a standard benchmark with 1,128 records
(Delaney, J. Chem. Inf. Comput. Sci. 2004, 44, 1000–1005). The target is the base-10
logarithm of aqueous solubility,

$$
y = \log_{10}\!\left(S/(1\,\mathrm{mol\,L^{-1}})\right),
$$

where $S$ is the solubility in mol/L. Working in log space is standard, since solubility
spans many orders of magnitude. This example splits rows randomly. Section 7 keeps identical structures together, so its test scores are not directly comparable.

### Complete Workflow

??? note "Example"

    ```python
    import pandas as pd
    import numpy as np
    from rdkit import Chem
    from rdkit.Chem import Descriptors
    from sklearn.model_selection import train_test_split, cross_val_score
    from sklearn.model_selection import KFold
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
    import matplotlib.pyplot as plt

    # Step 1: Load data
    url = "https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/delaney-processed.csv"
    df = pd.read_csv(url)
    print(f"Dataset size: {len(df)}")

    # Step 2: Calculate Descriptors
    def calculate_descriptors(smiles):
        mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) and smiles.strip() else None
        if mol is None:
            return None

        return {
            'MW': Descriptors.MolWt(mol),
            'LogP': Descriptors.MolLogP(mol),
            'NumHDonors': Descriptors.NumHDonors(mol),
            'NumHAcceptors': Descriptors.NumHAcceptors(mol),
            'TPSA': Descriptors.TPSA(mol),
            'NumRotatableBonds': Descriptors.NumRotatableBonds(mol),
            'NumAromaticRings': Descriptors.NumAromaticRings(mol),
            'NumRings': Descriptors.RingCount(mol),
            'MolMR': Descriptors.MolMR(mol),
            'FractionCSP3': Descriptors.FractionCSP3(mol),
        }

    # Build features and targets together so that they stay aligned even if
    # some SMILES fail to parse. (Slicing y with [:len(X)] would silently
    # mispair rows whenever a molecule in the middle is dropped.)
    target_col = 'measured log solubility in mols per litre'

    records, targets, valid_smiles = [], [], []
    for smiles, solubility in zip(df['smiles'], df[target_col]):
        descriptors = calculate_descriptors(smiles)
        if descriptors is not None and np.isfinite(solubility):
            records.append(descriptors)
            targets.append(solubility)
            valid_smiles.append(smiles)

    X_desc = pd.DataFrame(records)
    y = np.array(targets)

    print(f"Valid molecules: {len(X_desc)}")

    # Step 3: Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X_desc, y, test_size=0.2, random_state=42
    )

    # Step 4: Train model
    # Note: feature scaling is intentionally omitted here. Random forests
    # split on ordered feature values, so ordinary standardization is
    # generally unnecessary. Scaling matters for many regularized linear
    # models, SVMs, k-NN methods and neural networks.
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    # Step 5: Cross-validation on the training partition only.
    # Keep the test set completely separate from model development.
    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = cross_val_score(
        model, X_train, y_train, cv=cv, scoring="r2"
    )
    print(f"\n5-fold CV R²: {cv_scores.mean():.3f} ± {cv_scores.std():.3f}")

    # Step 6: Evaluate on the held-out rows. Repeat measurements may share a structure.
    y_pred = model.predict(X_test)

    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    print("\nResults (random split):")
    print(f"RMSE: {rmse:.3f}")
    print(f"MAE:  {mae:.3f}")
    print(f"R²:   {r2:.3f}")

    # Step 7: Visualize
    plt.figure(figsize=(8, 8))
    plt.scatter(y_test, y_pred, alpha=0.5)
    plt.plot( [y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
    plt.xlabel('Measured log₁₀(S / 1 mol L⁻¹)')
    plt.ylabel('Predicted log₁₀(S / 1 mol L⁻¹)')
    plt.title(f'Predictions (R² = {r2:.3f})')
    plt.axis('equal')
    plt.tight_layout()
    plt.savefig('solubilities.png', dpi=300, bbox_inches='tight')
    plt.close()

    # Step 8: Feature Importance
    importances = model.feature_importances_
    feature_importance_df = pd.DataFrame({ 'feature': X_desc.columns, 'importance': importances
    }).sort_values('importance', ascending=False)

    print("\nTop 5 most important features:")
    print(feature_importance_df.head())
    ```

The exact scores depend on the split, dataset version, chosen descriptors, and
model hyperparameters. Here, RMSE and MAE are measured in base-10 logarithmic
solubility units. Feature importances describe model behavior, not causation.

### Scaffold-Based Evaluation

A random split can place molecules with the same scaffold in both training and test
sets, which may make the evaluation optimistic for novel chemical series. A scaffold
split holds entire structural families out and tests a different generalization
question. It may yield lower scores, but neither split is universally preferable:
choose the evaluation strategy that reflects the intended use of the model.

??? note "Example"

    ```python
    # Use the molecule list and descriptor data from the preceding example.
    # GroupShuffleSplit keeps each Murcko scaffold in one partition.
    from rdkit.Chem.Scaffolds import MurckoScaffold
    from sklearn.model_selection import GroupShuffleSplit

    scaffold_groups = [
        MurckoScaffold.MurckoScaffoldSmiles(
            mol=Chem.MolFromSmiles(smiles)
        )
        for smiles in valid_smiles
    ]

    splitter = GroupShuffleSplit(
        n_splits=1, test_size=0.2, random_state=42
    )
    train_idx, test_idx = next(
        splitter.split(X_desc, y, groups=scaffold_groups)
    )
    assert not (set(np.array(scaffold_groups)[train_idx]) &
                set(np.array(scaffold_groups)[test_idx]))

    X_arr = X_desc.to_numpy()
    X_train_s, X_test_s = X_arr[train_idx], X_arr[test_idx]
    y_train_s, y_test_s = y[train_idx], y[test_idx]

    model_s = RandomForestRegressor(n_estimators=100, random_state=42)
    model_s.fit(X_train_s, y_train_s)

    y_pred_s = model_s.predict(X_test_s)

    print(f"Scaffold split: {len(train_idx)} training and {len(test_idx)} test molecules")
    print(f"RMSE: {np.sqrt(mean_squared_error(y_test_s, y_pred_s)):.3f}")
    print(f"MAE:  {mean_absolute_error(y_test_s, y_pred_s):.3f}")
    print(f"R²:   {r2_score(y_test_s, y_pred_s):.3f}")
    ```

## 6. Practical Example: Working with SELFIES

SELFIES (Self-Referencing Embedded Strings) provides a token-based representation
that can be useful for molecular generation. Unlike ordinary SMILES, properly formed
SELFIES token sequences follow grammar rules designed to decode into chemically
valid molecular graphs within the supported constraints. This does not guarantee
that the resulting molecules are stable, synthesizable, or biologically useful.

The following short example encodes three molecules, decodes them, and calculates
descriptors using RDKit. It also illustrates a simple token modification.
For more extensive descriptor and molecular-graph examples, see Sections 2.6
and 2.7.

??? note "Example"

    ```python
    # Install if necessary: pip install selfies rdkit pandas
    import pandas as pd
    import selfies as sf
    from rdkit import Chem
    from rdkit.Chem import Descriptors, QED

    # 1. Convert SMILES representations to SELFIES.
    smiles_list = [
        "CCO",                            # Ethanol
        "CC(=O)Oc1ccccc1C(=O)O",         # Aspirin
        "Cn1c(=O)c2c(ncn2C)n(C)c1=O",  # Caffeine
    ]
    selfies_list = [sf.encoder(s) for s in smiles_list]

    # 2. Decode the SELFIES strings and calculate descriptors.
    rows = []
    for original_smiles, selfies_string in zip(smiles_list, selfies_list):
        decoded_smiles = sf.decoder(selfies_string)
        mol = Chem.MolFromSmiles(decoded_smiles)

        if mol is None:
            raise ValueError(f"RDKit cannot parse: {decoded_smiles}")

        rows.append({
            "Original SMILES": original_smiles,
            "SELFIES": selfies_string,
            "Decoded SMILES": Chem.MolToSmiles(mol),
            "Molecular weight": Descriptors.MolWt(mol),
            "LogP": Descriptors.MolLogP(mol),
            "QED": QED.qed(mol),
        })

    print(pd.DataFrame(rows).to_string(index=False))

    # 3. Modify an ethanol SELFIES string by adding a carbon token.
    ethanol_selfies = sf.encoder("CCO")
    modified_selfies = ethanol_selfies + "[C]"
    modified_smiles = sf.decoder(modified_selfies)

    print("\nOriginal ethanol SELFIES:", ethanol_selfies)
    print("Modified SELFIES:", modified_selfies)
    print("Decoded modified molecule:", modified_smiles)
    print("Valid RDKit molecule:",
          Chem.MolFromSmiles(modified_smiles) is not None)
    ```

The decoded SMILES may differ from the original text because several SMILES
strings can describe the same molecular graph. Appending `[C]` to ethanol gives `CCOC` (methoxyethane). Explain why this is an ether. For molecular generation,
the model must learn which SELFIES sequences produce *desirable* molecules,
and generated candidates still require chemical and experimental validation.

## 7. Practical Example: A Complete ML Pipeline

### Task

Build a complete machine learning pipeline to predict molecular solubility. The dataset is
the ESOL (Delaney) set (J. Chem. Inf. Comput. Sci. 2004, 44, 1000–1005,
[link](https://pubs.acs.org/doi/10.1021/ci034243x)).

### Dataset

In this example, we construct a complete machine learning workflow for predicting 
**aqueous solubility** from molecular descriptors.
The dataset is the processed **Delaney ESOL dataset**, which contains molecular structures 
represented as SMILES strings together with experimentally measured logarithmic aqueous solubilities.

The Python blocks in this section form **one sequential example**: run them in
order in the same notebook or Python session. Each step reuses variables defined
in preceding steps. The optional SHAP example fits a separate demonstration model and can be skipped.

The target property is

$$
y = \log_{10} \left( S_{\mathrm{mol/L}} \right),
$$

where $S_{\mathrm{mol/L}}$ is the aqueous solubility expressed in moles per liter.

??? note "Example"

    ```python
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt

    from rdkit import Chem
    from rdkit.Chem import Descriptors

    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    from sklearn.linear_model import Ridge, Lasso
    from sklearn.ensemble import ( RandomForestRegressor, GradientBoostingRegressor)
    from sklearn.svm import SVR

    from sklearn.model_selection import ( cross_val_score, RandomizedSearchCV)
    from sklearn.metrics import ( mean_absolute_error, mean_squared_error, r2_score)

    # Load the ESOL dataset
    url = (
        "https://deepchemdata.s3-us-west-1.amazonaws.com/"
        "datasets/"
        "delaney-processed.csv"
    )

    data = pd.read_csv(url)

    # Column names in the processed ESOL dataset
    smiles_col = "smiles"

    target_col = ( "measured log solubility in mols per litre")

    print(f"Dataset size: {len(data)}")
    print(data.head())
    print("\nColumn names:")
    print(data.columns.tolist())
    ```

The dataset contains both molecular structures and several previously calculated properties. 
In this example, however, molecular descriptors are recalculated directly from the SMILES 
strings using RDKit. Exclude the supplied ESOL model predictions from the inputs to avoid relying on a model fitted to these data.

### Step 1: Feature Engineering

Machine learning algorithms require numerical inputs. The molecular SMILES strings are therefore 
converted into a collection of physicochemical and structural descriptors.
For molecule $i$, the resulting feature vector can be represented as

$$
\mathbf{x}_i = [ MW, LogP, HBD, HBA, N_{\mathrm{rot}}, N_{\mathrm{arom}}, TPSA, \ldots ].
$$

These descriptor vectors are combined into a feature matrix

$$
X \in \mathbb{R}^{N\times F},
$$

where $N$ is the number of molecules and $F$ is the number of molecular descriptors.

??? note "Example"

    ```python
    def calculate_molecular_features(smiles):
        """
        Calculate molecular descriptors
        from a SMILES string.
        """

        mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) and smiles.strip() else None

        if mol is None:
            return None

        features = {

            "MolWt":
                Descriptors.MolWt(mol),

            "LogP":
                Descriptors.MolLogP(mol),

            "NumHDonors":
                Descriptors.NumHDonors(mol),

            "NumHAcceptors":
                Descriptors.NumHAcceptors(mol),

            "NumRotatableBonds":
                Descriptors.NumRotatableBonds(mol),

            "NumAromaticRings":
                Descriptors.NumAromaticRings(mol),

            "TPSA":
                Descriptors.TPSA(mol),

            "NumHeteroatoms":
                Descriptors.NumHeteroatoms(mol),

            "NumRings":
                Descriptors.RingCount(mol),

            "NumSaturatedRings":
                Descriptors.NumSaturatedRings(mol),
        }

        return features

    # Calculate descriptors for all molecules.
    # valid_indices holds positions, so select with .iloc rather than .loc:
    # the two agree only while the DataFrame keeps a default RangeIndex.
    features_list = []
    valid_indices = []

    targets = data[target_col].to_numpy()

    for idx, smiles in enumerate( data[smiles_col]):

        features = ( calculate_molecular_features( smiles))

        if features is not None and np.isfinite(targets[idx]):

            features_list.append(features)
            valid_indices.append(idx)

    # Construct feature matrix
    X = pd.DataFrame(features_list)

    # Experimental solubility target
    y = data[target_col].iloc[ valid_indices ].reset_index( drop=True)

    print(f"\nFeature matrix shape: {X.shape}")
    print(f"Target shape: {y.shape}")
    print( f"Valid molecules: " f"{len(valid_indices)} / {len(data)}")
    print("\nFeatures:")
    print(X.columns.tolist())
    ```

Tracking the valid molecule indices ensures that the descriptor matrix $X$ and 
target vector $y$ remain aligned if any SMILES string fails to parse.

### Step 2: Data Validation and Exploration

Before training a model, the generated descriptors and target values should be 
inspected for missing values, unusual ranges, and potential errors.
Simple exploratory analysis can also reveal relationships between individual 
descriptors and the target property.
The Pearson correlation coefficient between a descriptor $x$ and the target $y$ is

$$
r_{xy} = \frac{ \operatorname{cov}(x,y) }{ \sigma_x \sigma_y }.
$$

Pearson correlation is undefined for constant variables. It measures linear association and should not be interpreted as a
measure of causality or as a complete description of predictive importance.

??? note "Example"

    ```python
    # Check missing values
    print("\nMissing values:")
    print(X.isnull().sum())

    # Check for non-finite values
    print( "\nNon-finite feature values:", np.sum( ~np.isfinite( X.to_numpy())))

    # Stop if a descriptor or target is invalid before proceeding.
    if not (np.isfinite(X.to_numpy()).all() and np.isfinite(y.to_numpy()).all()):

        raise ValueError("Investigate non-finite descriptors or targets before splitting.")

    # Check for equivalent SMILES and keep each molecular graph in one partition.
    valid_smiles = data[smiles_col].iloc[valid_indices].reset_index(drop=True)

    groups = valid_smiles.map(lambda s: Chem.MolToSmiles(Chem.MolFromSmiles(s)))
    print("Repeated structures:", groups.duplicated().sum())
    # Keep replicate measurements together, even if the labels differ.
    # Check whether temperature, pH or other conditions explain differences.

    # Feature-target correlations are calculated on the training set
    # in Step 3, after the data have been split.
    ```

The duplicate check reports 11 repeated canonical structures in this version of ESOL, so a
plain random split could place the same molecule, measured twice, on both sides of the split.
Grouping on the canonical SMILES prevents that.

A strong individual correlation may indicate that a descriptor contains 
useful information about solubility. However, nonlinear models can also 
learn relationships from descriptors that show relatively weak linear correlations.

### Step 3: Train-Test Split

The dataset is divided into a **training set** and an independent **test set**. 
The training set is used for model fitting, cross-validation, model selection, and 
hyperparameter optimization.

The test set is kept separate until the final evaluation.

??? note "Example"

    ```python
    from sklearn.model_selection import GroupShuffleSplit, GroupKFold
    split = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=42)
    train_idx, test_idx = next(split.split(X, y, groups))
    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
    train_groups = groups.iloc[train_idx]
    assert set(train_groups).isdisjoint(groups.iloc[test_idx])

    print( f"\nTraining set size: " f"{len(X_train)}")
    print( f"Test set size: " f"{len(X_test)}")

    print(X_train.describe(), y_train.describe())  # Explore only the training partition.
    # The held-out test set must not influence feature selection.
    correlations = X_train.corrwith(y_train).sort_values()

    plt.figure(figsize=(10, 8))
    correlations.plot(kind="barh")
    plt.xlabel("Pearson Correlation with Solubility")
    plt.title("Training-Set Feature-Target Correlations")
    plt.tight_layout()
    plt.savefig("feature_correlations.png", dpi=300, bbox_inches="tight")
    plt.close()
    ```

This random split groups identical canonical SMILES. To assess transfer to new ring systems,
use Murcko scaffolds as groups in both the outer split and cross-validation. This keeps molecules
with the same scaffold together, although molecules with different scaffolds can still be similar.

### Step 4: Preprocessing

Different machine learning algorithms have different preprocessing requirements.

Models such as Ridge regression, Lasso regression, and Support Vector Regression are 
sensitive to the scale of the input features. For these models, the descriptors are 
standardized according to

$$
x_j' = \frac{ x_j-\mu_j }{ \sigma_j }.
$$

Tree-based models such as Random Forests and Gradient Boosting do not generally 
require feature standardization because their splits are based on feature thresholds.

To prevent **data leakage**, preprocessing is incorporated into a scikit-learn `Pipeline`. 
This ensures that the scaler is fitted only to the training portion of each cross-validation fold.

??? note "Example"

    ```python
    # Define model pipelines

    models = {

        "Ridge":

            Pipeline([ ("scaler",StandardScaler()), ("model",Ridge(alpha=1.0)) ]),

        "Lasso":

            Pipeline([ ("scaler",StandardScaler()), ("model",Lasso(alpha=0.1,max_iter=10000)) ]),

        "Random Forest":

            Pipeline([ ( "model", RandomForestRegressor( n_estimators=200, random_state=42, n_jobs=1)) ]),

        "Gradient Boosting":

            Pipeline([ ( "model", GradientBoostingRegressor( n_estimators=100, random_state=42)) ]),

        "SVR":

            Pipeline([ ("scaler",StandardScaler()), ( "model", SVR( kernel="rbf", C=1.0)) ])
    }
    ```

The important advantage of this design is that every model receives the 
preprocessing appropriate for that algorithm while retaining a common 
interface for training and prediction.

### Step 5: Model Training with Cross-Validation

Rather than selecting a model from a single train-test result, several algorithms can be 
compared using cross-validation on the training set.
For $K$-fold cross-validation, the training data are divided into $K$ folds. Each model is 
trained on $K-1$ folds and evaluated on the remaining fold. This process is repeated until 
every fold has been used for validation.

For regression, the coefficient of determination is

$$
R^2 = 1- \frac{ \sum_i (y_i-\hat{y}_i)^2 }{ \sum_i (y_i-\bar{y})^2 }.
$$

Higher values indicate better predictive performance, with

$$
R^2=1
$$

representing perfect predictions.

??? note "Example"

    ```python
    # Define cross-validation strategy
    cv = GroupKFold(n_splits=5)  # Use the same molecular groups for every candidate.

    # Compare models
    print( "\nCross-validation results:")

    cv_results = {}

    for name, model in models.items():

        scores = cross_val_score(model, X_train, y_train, groups=train_groups, cv=cv, scoring="r2", n_jobs=1)
        cv_results[name] = scores

        print( f"{name:20s}: " f"R² = " f"{scores.mean():.3f} " f"± " f"{scores.std():.3f}")

    # Select the model with the highest mean CV R²
    best_model_name = max( cv_results, key=lambda name: cv_results[name].mean())

    print( f"\nBest model: " f"{best_model_name}")
    ```

Cross-validation is performed only on the training data. The test set 
remains untouched during model comparison.

### Step 6: Hyperparameter Tuning

Once the best-performing model family has been selected, its hyperparameters 
can be tuned using cross-validation. This shortcut can miss a family that performs poorly at its default settings but improves with tuning.
The appropriate hyperparameters depend on the selected algorithm. For example, 
a Random Forest can be tuned by varying the number of trees, maximum tree depth, 
minimum number of samples required for splitting, and number of features considered at each split.

To make the workflow general, a separate search space is defined for each candidate model.

??? note "Example"

    ```python
    # Hyperparameter search spaces

    search_spaces = {

        "Ridge": { "model__alpha": [0.01,0.1,1.0,10.0,100.0] },


        "Lasso": { "model__alpha": [0.001,0.01,0.1,1.0] },

        "Random Forest": {

            "model__n_estimators":
                [100,200,500],

            "model__max_depth":
                [10,20,30,None],

            "model__min_samples_split":
                [2,5,10],

            "model__min_samples_leaf":
                [1,2,4],

            "model__max_features":
                ["sqrt","log2",0.5,1.0]
        },

        "Gradient Boosting": {

            "model__n_estimators":
                [100,200,500],

            "model__learning_rate":
                [0.01,0.05,0.1],

            "model__max_depth":
                [2,3,5],

            "model__min_samples_leaf":
                [1,2,4]
        },


        "SVR": {

            "model__C":
                [0.1,1.0,10.0,100.0],

            "model__gamma":
                ["scale","auto",0.01,0.1],

            "model__epsilon":
                [0.01,0.1,0.2]
        }
    }

    # Tune the selected model. Small search spaces need fewer trials.
    random_search = RandomizedSearchCV(

        estimator=models[ best_model_name ],
        param_distributions= search_spaces[ best_model_name ],

        n_iter=(20 if best_model_name not in {"Ridge", "Lasso"}
                else len(search_spaces[best_model_name]["model__alpha"])),
        cv=cv,
        scoring="r2",
        random_state=42,
        n_jobs=1,
        verbose=1,
        refit=True
    )

    random_search.fit(X_train, y_train, groups=train_groups)

    print("\nBest parameters:")
    print(random_search.best_params_)
    print( f"\nBest CV R²: " f"{random_search.best_score_:.3f}")

    # Best fitted pipeline
    best_model = (random_search.best_estimator_)
    ```

The parameter names contain the prefix `model__` because the estimator is 
stored inside a scikit-learn `Pipeline`.
The best CV score was used for selection and can be optimistic. The test set remains separate.

### Step 7: Final Evaluation

After model selection and hyperparameter tuning, the optimized pipeline is 
evaluated on the independent test set.
Three common regression metrics are used: the **Mean Absolute Error (MAE)**, the
**Root Mean Squared Error (RMSE)**, and the coefficient of determination ($R^2$).
 
??? note "Example"

    ```python
    # Predictions
    y_pred_train = best_model.predict( X_train)
    y_pred_test = best_model.predict( X_test)

    # Training metrics
    train_r2 = r2_score( y_train, y_pred_train)
    train_rmse = np.sqrt( mean_squared_error( y_train, y_pred_train))
    train_mae = mean_absolute_error( y_train, y_pred_train)

    # Test metrics
    test_r2 = r2_score( y_test, y_pred_test)
    test_rmse = np.sqrt( mean_squared_error( y_test, y_pred_test))
    test_mae = mean_absolute_error( y_test, y_pred_test)

    # Compare with a baseline that always predicts the training mean.
    print(f"Baseline test RMSE: {np.sqrt(np.mean((y_test - y_train.mean())**2)):.3f}")
    print("\nFinal results:")
    print( "Training - " f"R²: {train_r2:.3f}, " f"RMSE: {train_rmse:.3f}, " f"MAE: {train_mae:.3f}")
    print( "Test     - " f"R²: {test_r2:.3f}, " f"RMSE: {test_rmse:.3f}, " f"MAE: {test_mae:.3f}")

    r2_gap = (train_r2 - test_r2)

    print( f"\nTrain-test R² gap: " f"{r2_gap:.3f}")
    ```

A substantially better training score than test score can be evidence of overfitting, 
but no single threshold establishes whether a model generalizes well. The train-test 
difference should be interpreted together with cross-validation performance, dataset 
size, split strategy, and the intended application domain.

MAE and RMSE are in base-10 log solubility units. An absolute error of one log unit corresponds to a tenfold discrepancy in molar solubility.

### Step 8: Visualization and Analysis

Predicted-versus-observed plots provide a convenient visual representation of model 
performance. Perfect predictions lie on the diagonal line

$$
\hat{y}=y.
$$

Residuals provide additional information about prediction errors and are defined as

$$
e_i=y_i-\hat{y}_i.
$$

Residual patterns may reveal systematic model errors, regions of poor predictive performance, 
or unusually difficult molecules.

??? note "Example"

    ```python
    # Predicted vs. observed values
    fig, axes = plt.subplots(1,2,figsize=(14, 6))

    # Training data
    axes[0].scatter(
        y_train,
        y_pred_train,
        alpha=0.5
    )

    train_min = min( y_train.min(), y_pred_train.min())
    train_max = max( y_train.max(), y_pred_train.max())
    axes[0].plot( [train_min, train_max], [train_min, train_max], linestyle="--")
    axes[0].set_xlabel("Experimental log₁₀(S / 1 mol L⁻¹)")
    axes[0].set_ylabel("Predicted log₁₀(S / 1 mol L⁻¹)")
    axes[0].set_title( f"Training Set " f"(R² = {train_r2:.3f})")

    # Test data
    axes[1].scatter(y_test,y_pred_test,alpha=0.5)
    test_min = min( y_test.min(), y_pred_test.min())
    test_max = max( y_test.max(), y_pred_test.max())

    axes[1].plot( [test_min, test_max], [test_min, test_max], linestyle="--")
    axes[1].set_xlabel("Experimental log₁₀(S / 1 mol L⁻¹)")
    axes[1].set_ylabel("Predicted log₁₀(S / 1 mol L⁻¹)")
    axes[1].set_title( f"Test Set " f"(R² = {test_r2:.3f})")

    plt.tight_layout()
    plt.savefig("predicted_solubility.png",dpi=300,bbox_inches="tight")
    plt.close()
    ```

#### Permutation Feature Importance

Because several different model families are considered in this workflow, 
**permutation importance** provides a convenient model-independent method for 
estimating which descriptors are important to the final model.

Permutation importance measures the decrease in predictive performance after 
randomly shuffling one feature while leaving the others unchanged.

??? note "Example"

    ```python
    from sklearn.inspection import ( permutation_importance)

    # Analyze final-model importance on the independent test set.
    # Do not use these results for further feature selection or tuning.
    result = permutation_importance(
        best_model,
        X_test,
        y_test,
        scoring="r2",
        n_repeats=20,
        random_state=42,
        n_jobs=1
    )

    importance_df = pd.DataFrame({

        "feature":
            X.columns,

        "importance":
            result.importances_mean,

        "std":
            result.importances_std

    }).sort_values(
        "importance",
        ascending=False
    )

    print("\nPermutation feature importance:")
    print(importance_df.head(10))

    # Plot feature importance
    top_features = ( importance_df.head(10) .sort_values("importance"))
    plt.figure(figsize=(10, 6))
    plt.barh(top_features["feature"],top_features["importance"])
    plt.xlabel("Decrease in Test R²")
    plt.title("Permutation Feature Importance")
    plt.tight_layout()
    plt.savefig("best_feature_importance.png",dpi=300,bbox_inches="tight")
    plt.close()
    ```


Permutation importance describes how strongly the **trained model** relies on each 
descriptor for this particular evaluation dataset. It should not be interpreted as 
evidence that the descriptor has a causal relationship with solubility.

#### Residual Analysis

??? note "Example using the predictions from Step 7"

    ```python
    residuals = ( y_test.to_numpy() - y_pred_test)

    # Residuals vs. predicted values
    plt.figure(figsize=(8, 6))
    plt.scatter(y_pred_test,residuals,alpha=0.5)
    plt.axhline(y=0,linestyle="--")
    plt.xlabel("Predicted log₁₀(S / 1 mol L⁻¹)")
    plt.ylabel("Residual (log₁₀ units)")
    plt.title("Residual Plot")
    plt.tight_layout()
    plt.savefig("residual_plot.png",dpi=300,bbox_inches="tight")
    plt.close()

    # Residual distribution
    plt.figure(figsize=(8, 6))
    plt.hist(residuals,bins=30)
    plt.xlabel("Residual (log₁₀ units)")
    plt.ylabel("Frequency")
    plt.title("Residual Distribution")
    plt.tight_layout()
    plt.savefig("residual_distribution.png",dpi=300,bbox_inches="tight")
    plt.close()
    ```

For nonlinear machine learning models, residuals are not required to follow a normal 
distribution. The purpose of these plots is therefore primarily diagnostic: they help 
identify systematic bias, heteroscedasticity, large errors, and unusual regions of 
the prediction space. With the sign convention above, a positive residual means that the model underestimated solubility.

#### Model Interpretability with SHAP

**SHAP (SHapley Additive exPlanations)** is an explainable artificial intelligence (XAI) method used 
to interpret the predictions of trained machine learning models, including neural networks. Based on 
Shapley values from cooperative game theory, SHAP estimates how much each input feature contributes 
to an individual prediction relative to a reference value. For a model $f_\theta(\mathbf{x})$, the 
prediction can be expressed approximately through an additive explanation:

$$
f_\theta(\mathbf{x}) = \phi_0 + \sum_{j=1}^{F}\phi_j,
$$

where $\phi_0$ is the baseline prediction, $F$ is the number of input features, and $\phi_j$ represents 
the contribution of feature $j$. A positive SHAP value increases the prediction relative to the baseline, 
while a negative value decreases it.

In molecular and chemical engineering applications, SHAP can help identify which molecular descriptors, 
spectral regions, or process variables influence neural network predictions. For example, when predicting 
aqueous solubility, SHAP can reveal how molecular weight, lipophilicity (LogP), and polar surface area 
contribute to the predicted value. SHAP can provide both **local explanations** for individual predictions 
and **global insights** by summarizing feature contributions across a dataset. However, these explanations 
describe the behavior of the trained model rather than establishing causal relationships, and their 
interpretation can be affected by correlated features and the choice of reference data.

??? note "Advanced: explain a separate Random Forest with SHAP (optional, requires shap)"

    ```python
    import numpy as np
    import pandas as pd
    # Independent demonstration. Keep the pipeline inputs, splits and predictions from Steps 1–7 intact.
    # The plots are saved with savefig, which also works in a notebook.
    import matplotlib.pyplot as plt
    import shap

    from rdkit import Chem
    from rdkit.Chem import Descriptors, Crippen

    from sklearn.ensemble import RandomForestRegressor
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import mean_absolute_error, r2_score

    # 1. Load the ESOL dataset
    url = (
        "https://deepchemdata.s3-us-west-1.amazonaws.com/"
        "datasets/delaney-processed.csv"
    )

    shap_data = pd.read_csv(url)
    shap_smiles_col = "smiles"
    shap_target_col = "measured log solubility in mols per litre"

    # 2. Calculate molecular descriptors
    def calculate_shap_descriptors(smiles):

        mol = Chem.MolFromSmiles(str(smiles))

        if mol is None:
            return None

        return {
            "MolWt": Descriptors.MolWt(mol),
            "LogP": Crippen.MolLogP(mol),
            "TPSA": Descriptors.TPSA(mol),
            "HBD": Descriptors.NumHDonors(mol),
            "HBA": Descriptors.NumHAcceptors(mol),
            "RotatableBonds": Descriptors.NumRotatableBonds(mol),
            "AromaticRings": Descriptors.NumAromaticRings(mol),
            "RingCount": Descriptors.RingCount(mol),
            "FractionCSP3": Descriptors.FractionCSP3(mol)
        }

    rows = []

    for _, sample in shap_data.iterrows():

        if pd.isna(sample[shap_smiles_col]) or pd.isna(sample[shap_target_col]):
            continue

        features = calculate_shap_descriptors(sample[shap_smiles_col])

        if features is not None:

            features["logS"] = float(sample[shap_target_col])
            rows.append(features)

    shap_df = pd.DataFrame(rows)

    shap_X = shap_df.drop(columns="logS")
    shap_y = shap_df["logS"]

    # 3. Train-test split
    shap_X_train, shap_X_test, shap_y_train, shap_y_test = train_test_split( shap_X, shap_y, test_size=0.20, random_state=42)

    # 4. Train Random Forest regression model
    shap_model = RandomForestRegressor(
        n_estimators=200,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=1
    )

    shap_model.fit(shap_X_train, shap_y_train)
    shap_y_pred = shap_model.predict(shap_X_test)

    print("SHAP demonstration (random row split), MAE:", mean_absolute_error(shap_y_test, shap_y_pred))
    print("SHAP demonstration (random row split), R²:", r2_score(shap_y_test, shap_y_pred))

    # 5. Calculate SHAP values
    # Reference dataset for SHAP
    background = shap_X_train.sample( n=min(100, len(shap_X_train)), random_state=42)

    # Explain 60 test molecules
    X_explain = shap_X_test.iloc[:60]

    explainer = shap.TreeExplainer( shap_model, data=background, feature_perturbation="interventional")

    shap_values = explainer(X_explain)

    # 6. Global SHAP feature importance
    shap.plots.bar( shap_values, max_display=10, show=False)
    plt.savefig( "shap_global_importance.png", dpi=300, bbox_inches="tight")
    plt.close()

    # 7. SHAP beeswarm plot
    shap.plots.beeswarm( shap_values, max_display=10, show=False)
    plt.savefig( "shap_beeswarm.png", dpi=300, bbox_inches="tight")
    plt.close()

    # 8. Explain one molecular prediction
    shap.plots.waterfall( shap_values[0], max_display=10, show=False)
    plt.savefig( "shap_waterfall_molecule.png", dpi=300, bbox_inches="tight")
    plt.close()

    # 9. Verify the SHAP decomposition
    prediction = shap_model.predict(X_explain.iloc[[0]])[0]
    reconstructed = ( shap_values.base_values[0] + shap_values.values[0].sum())
    print("\nPrediction:", prediction)
    print("Baseline + SHAP values:", reconstructed)
    ```

### Step 9: Model Persistence and Prediction of New Molecules

Once the final model has been selected, it can be saved for later use.
Because preprocessing and prediction are contained inside the same scikit-learn `Pipeline`, 
the fitted scaler (if present) and estimator can be saved together. The SMILES-to-descriptor function
is separate. Keep its code, feature definitions and library versions with the saved model so that
new molecules receive the same descriptors in the same order.

??? note "Example"

    ```python
    import joblib
    # Save the complete pipeline
    joblib.dump(best_model,"solubility_model.pkl")

    print("\nModel saved successfully.")

    # Load only trusted joblib files. Loading an untrusted file can execute arbitrary code.
    loaded_model = joblib.load( "solubility_model.pkl")

    # Demonstrate inference on ethanol. It may already occur in the dataset.
    new_smiles = "CCO"

    new_features = ( calculate_molecular_features( new_smiles))

    if new_features is None:

        raise ValueError( "Invalid SMILES string")

    # Preserve the same feature columns
    # used during model training
    new_X = pd.DataFrame([new_features]).loc[:, loaded_model.feature_names_in_]

    prediction = ( loaded_model.predict( new_X))

    print( f"\nPredicted log solubility " f"for {new_smiles}: " f"{prediction[0]:.3f}")
    ```


The prediction corresponds to

$$
\widehat{\log_{10} \left(S_{\mathrm{mol/L}}\right) }.
$$

If the predicted logarithmic solubility is denoted by $\hat{y}$, the 
corresponding predicted molar solubility can be recovered using

$$
\hat{S}_{\mathrm{mol/L}}=10^{\hat{y}}.
$$

For example, this can be calculated with

```python
predicted_molar_solubility = (10 ** prediction[0])

print("Predicted solubility:",predicted_molar_solubility,"mol/L")
```

This illustrates how to call a fitted QSPR model. Check the applicability domain and whether the compound
was in the training data before treating a prediction as evidence of generalization.


## 8. Practical Example: The QM9 Dataset

QM9 is a quantum-chemistry benchmark containing roughly 134,000 small organic
molecules with properties calculated using density functional theory (DFT) [Sci. Data 1:140022 (2014).].
This example predicts the energy of the highest occupied molecular orbital
(HOMO) using Morgan-style fingerprints and a Random Forest. It provides a
classical baseline; fingerprints do not explicitly describe 3D molecular geometry.

??? note "Advanced: QM9 with DeepChem (large download and substantial memory use)"

    ```python
    # QM9 Dataset: Predicting HOMO Energies with Random Forests
    import numpy as np
    import pandas as pd

    from pathlib import Path
    from time import perf_counter

    from rdkit import Chem, rdBase
    from rdkit.Chem import rdFingerprintGenerator

    from sklearn.ensemble import RandomForestRegressor
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

    # 1. Configuration
    start_time = perf_counter()

    # Directory containing the previously downloaded QM9 dataset
    data_dir = Path("qm9-data-day3")

    # Number of decision trees
    # Use 5 for a quick test or 100 for the complete exercise
    n_trees = 100

    # Morgan fingerprint parameters
    radius = 2
    fingerprint_size = 1024

    # Random seed for reproducibility
    random_seed = 42

    print("RDKit version:", rdBase.rdkitVersion)
    print("Data directory:", data_dir.resolve())

    # 2. Load molecular properties
    sdf_file = data_dir / "qm9.sdf"
    csv_file = data_dir / "qm9.sdf.csv"

    # Check that both files exist
    for file in [sdf_file, csv_file]:
        if not file.is_file():
            raise FileNotFoundError(f"File not found: {file.resolve()}")

    # Load molecular identifiers and HOMO energies
    df = pd.read_csv(csv_file, usecols=["mol_id", "homo"])

    print("\nNumber of molecules:", len(df))
    print("\nFirst five molecules:")
    print(df.head())

    # Extract molecular identifiers and HOMO energies
    molecule_ids = df["mol_id"].to_numpy()
    energies = df["homo"].to_numpy(dtype=float)

    # Check for invalid target values
    if not np.isfinite(energies).all():
        raise ValueError("The target column contains missing or infinite values.")

    if not df["mol_id"].is_unique:
        raise ValueError("Duplicate molecular identifiers detected.")

    # 3. Initialize the Morgan fingerprint generator
    # Radius 2 corresponds to ECFP4-type fingerprints
    generator = rdFingerprintGenerator.GetMorganGenerator(
        radius=radius, fpSize=fingerprint_size
    )

    # Allocate memory for binary fingerprints
    # uint8 reduces memory consumption
    fingerprints = np.zeros( (len(df), fingerprint_size), dtype=np.uint8)

    # Boolean array to identify molecules retained for training
    valid_molecules = np.zeros(len(df), dtype=bool)

    # Counters for rejected molecules
    invalid_count = 0
    disconnected_count = 0
    num_records = 0

    # 4. Read molecular structures and generate fingerprints
    print("\nGenerating molecular fingerprints...\n")

    fingerprint_start = perf_counter()

    # Read molecules sequentially to reduce memory consumption
    with sdf_file.open("rb") as source:

        supplier = Chem.ForwardSDMolSupplier(
            source, sanitize=True, removeHs=False, strictParsing=False)

        while True:

            # Suppress repetitive RDKit messages during molecule reading.
            # Molecular sanitization remains enabled.
            with rdBase.BlockLogs():
                try:
                    mol = next(supplier)
                except StopIteration:
                    break

            i = num_records
            num_records += 1

            if num_records > len(df):
                raise ValueError("The SDF contains more molecules than the CSV.")

            # Display progress every 10,000 molecules
            if num_records % 10000 == 0:

                elapsed = perf_counter() - fingerprint_start
                progress = 100 * num_records / len(df)

                print(
                    f"Processed {num_records:>7,} / {len(df):,} molecules "
                    f"({progress:5.1f}%) | "
                    f"Elapsed time: {elapsed:.1f} s",
                    flush=True
                )

            # Skip molecules that failed RDKit sanitization
            if mol is None:
                invalid_count += 1
                continue

            # Verify that the molecular structure matches its CSV label.
            # The SDF title begins with "gdb 1", whereas the CSV uses "gdb_1".
            title = mol.GetProp("_Name")
            sdf_id = "_".join(title.split()[:2])

            if sdf_id != molecule_ids[i]:
                raise ValueError(
                    f"Molecular identifier mismatch at record {num_records}: "
                    f"{sdf_id} != {molecule_ids[i]}"
                )

            # Exclude disconnected molecular structures
            if len(Chem.GetMolFrags(mol)) != 1:
                disconnected_count += 1
                continue

            # Generate the Morgan fingerprint
            fingerprints[i] = generator.GetFingerprintAsNumPy(mol)

            # Mark this molecule as valid
            valid_molecules[i] = True

    # Verify that both files contain the same number of records
    if num_records != len(df):
        raise ValueError("The SDF and CSV files have different record counts.")

    print("\nFingerprint generation completed!")

    # 5. Construct the feature matrix and target vector
    # Apply the same Boolean mask to features, targets, and identifiers.
    # This preserves the correspondence between molecules and energies.
    X = fingerprints[valid_molecules]
    y = energies[valid_molecules]
    ids = molecule_ids[valid_molecules]

    # Release the original fingerprint matrix
    del fingerprints

    print("\nDataset statistics:")
    print(f"Original molecules:       {len(df):,}")
    print(f"Invalid molecules:        {invalid_count:,}")
    print(f"Disconnected molecules:   {disconnected_count:,}")
    print(f"Retained molecules:       {len(y):,}")

    print("\nFeature matrix shape:", X.shape)
    print("Target vector shape:", y.shape)

    print( f"\nFingerprint generation time: " f"{perf_counter() - fingerprint_start:.2f} seconds")

    # 6. Split the dataset
    # Training set:   80%
    # Validation set: 10%
    # Test set:       10%

    indices = np.arange(len(y))
    train_idx, remaining_idx = train_test_split(
        indices, test_size=0.20, random_state=random_seed)

    val_idx, test_idx = train_test_split(
        remaining_idx, test_size=0.50, random_state=random_seed)

    # Extract features and targets
    X_train = X[train_idx]
    X_val = X[val_idx]
    X_test = X[test_idx]

    y_train = y[train_idx]
    y_val = y[val_idx]
    y_test = y[test_idx]

    print("\nDataset splits:")
    print("Training set:  ", X_train.shape)
    print("Validation set:", X_val.shape)
    print("Test set:      ", X_test.shape)

    # 7. Explore the target property
    # HOMO energies are expressed in Hartree
    print("\nHOMO energy statistics (training set):")

    print(f"Mean:              {np.mean(y_train):.6f} Hartree")
    print(f"Standard deviation:{np.std(y_train):.6f} Hartree")
    print(f"Minimum:           {np.min(y_train):.6f} Hartree")
    print(f"Maximum:           {np.max(y_train):.6f} Hartree")

    # 8. Define the Random Forest regression model
    model = RandomForestRegressor(
        n_estimators=n_trees,
        max_depth=None,
        max_features="sqrt",
        min_samples_split=2,
        min_samples_leaf=1,
        bootstrap=True,
        random_state=random_seed,
        n_jobs=1,       # Use one CPU worker
        verbose=2       # Display progress during training
    )

    # 9. Train the model
    print(f"\nTraining Random Forest with {n_trees} trees...\n")

    training_start = perf_counter()
    model.fit(X_train, y_train)
    training_time = perf_counter() - training_start

    print("\nTraining completed!")
    print(f"Training time: {training_time:.2f} seconds")

    # Disable verbose output during prediction
    model.set_params(verbose=0)

    # 10. Evaluate the model on the validation set
    y_val_pred = model.predict(X_val)

    val_mae = mean_absolute_error(y_val, y_val_pred)
    val_rmse = np.sqrt(mean_squared_error(y_val, y_val_pred))
    val_r2 = r2_score(y_val, y_val_pred)

    print("\nValidation performance:")
    print(f"MAE:  {val_mae:.6f} Hartree")
    print(f"RMSE: {val_rmse:.6f} Hartree")
    print(f"R²:   {val_r2:.4f}")

    # 11. Evaluate the model on the test set
    y_test_pred = model.predict(X_test)

    test_mae = mean_absolute_error(y_test, y_test_pred)
    test_rmse = np.sqrt(mean_squared_error(y_test, y_test_pred))
    test_r2 = r2_score(y_test, y_test_pred)

    print("\nTest performance:")
    print(f"MAE:  {test_mae:.6f} Hartree")
    print(f"RMSE: {test_rmse:.6f} Hartree")
    print(f"R²:   {test_r2:.4f}")

    # 12. Compare reference and predicted HOMO energies
    results = pd.DataFrame({
        "Molecule ID": ids[test_idx],
        "Reference HOMO (Hartree)": y_test,
        "Predicted HOMO (Hartree)": y_test_pred,
        "Absolute Error (Hartree)": np.abs(y_test - y_test_pred)
    })

    print("\nFirst 10 predictions:\n")
    display(results.head(10))

    # 13. Display total execution time
    total_time = perf_counter() - start_time

    print("\nExecution completed successfully!")
    print(f"Total execution time: {total_time:.2f} seconds")
    print(f"Total execution time: {total_time / 60:.2f} minutes")
    ```

Three points are worth keeping in mind when interpreting these results:

- **Target units** — The HOMO energies are extracted directly from the QM9
  dataset and are expressed in Hartree ($E_h$). Since no target normalization
  is performed, the predicted energies, MAE, and RMSE retain their original
  physical units. The coefficient of determination ($R^2$) is dimensionless.
  Energy values can be converted to electron volts using the following
  conversion factor.

    $$
    1\,E_h \approx 27.2114\,\mathrm{eV}
    $$

- **Representation limits** — Morgan fingerprints (ECFP-type fingerprints)
  encode local atomic environments and molecular connectivity without
  explicitly incorporating three-dimensional atomic coordinates. Although
  the QM9 dataset provides optimized molecular geometries, this information
  is not directly used by the random forest model. Consequently, different
  conformations of the same molecule can produce identical fingerprints
  despite having different electronic properties. Representations that
  incorporate molecular geometry, such as Coulomb matrices, SOAP descriptors,
  and three-dimensional graph neural networks, may improve the prediction
  of geometry-dependent electronic properties.

- **Data quality and preprocessing** — Some molecular structures in the
  downloaded dataset fail RDKit's chemical sanitization checks or contain
  disconnected fragments. These structures are excluded from this exercise
  before training. The same filtering procedure is applied to the molecular
  fingerprints and their corresponding target values to preserve their
  alignment. This illustrates the importance of validating scientific
  datasets before developing machine learning models.

## 9. Key Takeaways

### Molecular Representations

- **SMILES**: Compact text representation, requires careful handling
- **Fingerprints**: Fixed-length vectors, good for similarity and ML
- **Descriptors**: Interpretable features, require domain knowledge
- **Graphs**: Represent atoms, bonds, and potentially geometric relationships
- **Crystal representations**: Describe periodic lattices and atomic neighborhoods

### Traditional ML Methods

- **Random Forests**: Robust baseline, handles non-linearity, provides feature importance
- **Support vector methods**: Useful alternatives for structured numerical features;
  scaling is usually important
- **Gaussian processes**: Provide predictive uncertainty under modeling assumptions
- **Gradient boosting**: Competitive nonlinear baseline that benefits from tuning

### Best Practices

1. Always validate molecular structures
2. Choose random, scaffold, grouped, or temporal splits based on the intended application
3. Scale features appropriately for each algorithm
4. Compare multiple representations (descriptors vs fingerprints)
5. Report multiple metrics (RMSE, MAE, R²)
6. Analyze feature importance for insights
7. Prevent data leakage during preprocessing, feature selection, and model tuning
8. Record operating conditions and units for property measurements

### Common Pitfalls

- Choosing an evaluation split that does not match the intended prediction task
- Forgetting to scale features for SVMs
- Not handling invalid SMILES
- Overfitting due to small datasets
- Ignoring uncertainty, measurement conditions, and applicability domains


## 10. Resources and Further Reading

### Software Libraries

- **RDKit**: Cheminformatics toolkit - https://www.rdkit.org/
- **scikit-learn**: Machine learning library - https://scikit-learn.org/
- **Pandas**: Data manipulation - https://pandas.pydata.org/
- **Matplotlib**: Visualization
- **pymatgen**: Crystal structure representation - https://pymatgen.org/
- **Matminer**: Materials data and descriptors - https://hackingmaterials.lbl.gov/matminer/

### Databases

- **PubChem**: https://pubchem.ncbi.nlm.nih.gov/
- **ChEMBL**: https://www.ebi.ac.uk/chembl/
- **ZINC**: https://zinc.docking.org/
- **Materials Project**: https://materialsproject.org/
- **QM9**: http://quantum-machine.org/datasets/
- **Matbench**: https://matbench.materialsproject.org/

### Books and Papers

- "Molecular descriptors for chemoinformatics" - Todeschini & Consonni
- "Machine learning for molecular and materials science" - Butler et al.,
  *Nature* **559**, 547–555 (2018)
- "Deep learning for molecular design—a review of the state of the art" - Elton et al., 2019

### Tutorials

- RDKit Cookbook  https://www.rdkit.org/docs/Cookbook.html
- Scikit-learn User Guide  https://scikit-learn.org/stable/user_guide.html
- DeepChem Tutorials  https://deepchem.io/
- Daylight Theory Manual (SMILES reference) https://www.daylight.com/dayhtml/doc/theory/index.pdf 
- Gaussian Processes playground https://infallible-thompson-49de36.netlify.app/
