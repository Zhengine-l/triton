# Graph Data Generation for HamGNN

This directory contains the scripts used to generate the input file
`graph_data.npz` for [HamGNN](https://github.com/QuantumLab-ZY/HamGNN) from
[OpenMX](http://www.openmx-square.org/) output files.

## Files

| File | Description |
|------|-------------|
| `generate_graph_data.py` | Main script that reads OpenMX output and writes `graph_data.npz` |
| `graph_data_gen.yaml` | Sample configuration file |
| `utils_openmx/utils.py` | Constants, regex patterns, and PAO basis-set definitions |

## Requirements

```
numpy
torch
torch_geometric
pymatgen
natsort
tqdm
pyyaml
```

The `read_openmx` post-processing binary (distributed with OpenMX) must also
be compiled and available on your system.

## Quick start

1. Edit `graph_data_gen.yaml` to point at your OpenMX output directories and
   set the correct `nao_max` for the PAO basis sets you used in the calculation.

2. Run the script from the directory that contains `graph_data_gen.yaml`:

```bash
python generate_graph_data.py --config graph_data_gen.yaml
```

The script will iterate over all directories matched by the `scfout_paths`
glob pattern and write `graph_data.npz` into `graph_data_save_path`.

## Configuration

See the comments inside `graph_data_gen.yaml` for a description of every
parameter.

### Key parameters

| Parameter | Description |
|-----------|-------------|
| `nao_max` | Maximum orbitals per atom (14 / 19 / 26) |
| `soc_switch` | `true` for SOC Hamiltonian, `false` for non-SOC |
| `scfout_paths` | Glob pattern matching OpenMX output directories |
| `scfout_file_name` | Name of the `.scfout` file (use `overlap.scfout` for overlap-only) |
| `std_file_name` | Name of the `.std` output file; set to `null` if unavailable |
| `max_SCF_skip` | Skip structures whose last SCF step exceeds this value |

## Basis-set definitions

`utils_openmx/utils.py` defines `basis_def_14`, `basis_def_19`, and
`basis_def_26` — dictionaries mapping atomic number *Z* to a NumPy array of
orbital indices within the (nao_max × nao_max) Hamiltonian sub-matrix.

The default definitions assume a common set of OpenMX medium-accuracy PAO
basis sets (e.g. `s2p2d1` for first-row elements, `s3p2d1` for second-row
elements).  **You must update these definitions if your calculations use
different basis sets.**

## Output format

The output `graph_data.npz` is a NumPy archive containing a single array
`graph` whose entries are `torch_geometric.data.Data` objects with the
following attributes:

### Non-SOC (`soc_switch: false`)

| Attribute | Shape | Description |
|-----------|-------|-------------|
| `z` | `(N,)` | Atomic numbers |
| `cell` | `(1, 3, 3)` | Lattice vectors (Bohr) |
| `total_energy` | scalar | Total energy (Ha) |
| `pos` | `(N, 3)` | Atomic positions (Bohr) |
| `node_counts` | `(1,)` | Number of atoms |
| `edge_index` | `(2, E)` | Source/target atom indices |
| `inv_edge_idx` | `(E,)` | Index of the reverse edge |
| `nbr_shift` | `(E, 3)` | Real-space shift of neighbour (Bohr) |
| `cell_shift` | `(E, 3)` | Lattice-vector indices of neighbour |
| `hamiltonian` | `(N+E, nao_max²)` | Full Hamiltonian (Ha) |
| `overlap` | `(N+E, nao_max²)` | Overlap matrix |
| `Hon` / `Hoff` | `(N, nao_max²)` / `(E, nao_max²)` | On/off-site H |
| `Hon0` / `Hoff0` | `(N, nao_max²)` / `(E, nao_max²)` | On/off-site H₀ |
| `Son` / `Soff` | `(N, nao_max²)` / `(E, nao_max²)` | On/off-site S |

### SOC (`soc_switch: true`)

As above, plus:

| Attribute | Shape | Description |
|-----------|-------|-------------|
| `iHon` / `iHoff` | `(N, (2·nao_max)²)` / `(E, (2·nao_max)²)` | Imaginary part of SOC H |
| `iHon0` / `iHoff0` | same | Imaginary part of H₀ |
| `Lon` / `Loff` | `(N, nao_max², 3)` / `(E, nao_max², 3)` | Angular momentum L |
