'''
Description: Utility constants, regex patterns, and basis-set definitions
             used by generate_graph_data.py to parse OpenMX output and build
             the orbital sub-matrix masks for HamGNN graph construction.
version: 0.1
Author: Yang Zhong
Date: 2022-11-24 19:07:54
LastEditors: Yang Zhong
LastEditTime: 2023-12-18 16:13:22
'''

import re
import numpy as np

# ---------------------------------------------------------------------------
# Physical constants
# ---------------------------------------------------------------------------

# Bohr radius in Angstrom (1 a.u. = 0.529177211 Å).
# Used to convert lengths from Angstrom to Bohr: length_bohr = length_ang / au2ang
au2ang = 0.529177211

# ---------------------------------------------------------------------------
# Regex patterns for OpenMX .std standard-output files
# ---------------------------------------------------------------------------

# Matches the total-energy line, e.g.:
#   "   Utot.  =      -8759.547791218027 (Ha)"
# findall returns a list of (prefix_group, energy_string) tuples.
# Usage: float(pattern_eng.findall(content)[0][-1])
pattern_eng = re.compile(
    r'(Utot\.)\s*=\s*([-+]?\d+\.\d+(?:[eE][-+]?\d+)?)',
    re.MULTILINE,
)

# Matches SCF-iteration lines, e.g.:
#   "SCF=  120 NormRD= 2.59e-07 ..."
# findall returns a list of (prefix_group, scf_count_string) tuples.
# Usage: int(pattern_md.findall(content)[-1][-1])
pattern_md = re.compile(
    r'(SCF=\s*)(\d+)',
    re.MULTILINE,
)

# ---------------------------------------------------------------------------
# Regex patterns for OpenMX .dat input files
# ---------------------------------------------------------------------------

# Matches one atom entry inside <Atoms.SpeciesAndCoordinates> … >, e.g.:
#   "  1  Fe  0.000  0.000  0.000  3.5  3.5"
# findall returns a list of (species, x_str, y_str, z_str) tuples.
# Usage:
#   items = pattern_coor.findall(content)
#   species = [item[0] for item in items]
#   coords  = [item[1:] for item in items]
_FLOAT_RE = r'([-+]?\d+\.?\d*(?:[eE][-+]?\d+)?)'
pattern_coor = re.compile(
    r'\d+\s+([A-Za-z][a-z]?)\s+' + _FLOAT_RE + r'\s+' + _FLOAT_RE + r'\s+' + _FLOAT_RE,
    re.MULTILINE,
)

# Matches the 3×3 lattice-vector block inside <Atoms.UnitVectors> … >, e.g.:
#   "<Atoms.UnitVectors
#      5.430  0.000  0.000
#      0.000  5.430  0.000
#      0.000  0.000  5.430
#   Atoms.UnitVectors>"
# findall returns a list of 9-element tuples (a11,a12,a13, a21,a22,a23, a31,a32,a33).
# Usage:
#   latt_flat = pattern_latt.findall(content)[0]
#   latt = np.array([float(v) for v in latt_flat]).reshape(3, 3) / au2ang
pattern_latt = re.compile(
    r'<Atoms\.UnitVectors[^\n]*\n'
    r'\s*' + _FLOAT_RE + r'\s+' + _FLOAT_RE + r'\s+' + _FLOAT_RE + r'\s*\n'
    r'\s*' + _FLOAT_RE + r'\s+' + _FLOAT_RE + r'\s+' + _FLOAT_RE + r'\s*\n'
    r'\s*' + _FLOAT_RE + r'\s+' + _FLOAT_RE + r'\s+' + _FLOAT_RE,
    re.MULTILINE,
)

# ---------------------------------------------------------------------------
# Basis-set definitions
# ---------------------------------------------------------------------------
# basis_def_N[Z] = numpy array of orbital indices (0-based, length <= N) that
# element Z occupies inside the (N × N) on-site Hamiltonian sub-matrix.
#
# Orbital ordering follows the OpenMX PAO convention:
#   s1, s2, …  |  px1,py1,pz1, px2,py2,pz2, …  |  dxy1,dyz1,dz21,dxz1,dx2y21, …
#
# The number of PAO basis functions for each element is determined by the
# OpenMX basis-set string, e.g.:
#   "s2p2d1" → 2 s-type (2) + 2×3 p-type (6) + 1×5 d-type (5) = 13 orbitals
#   "s3p2d1" → 3 + 6 + 5 = 14 orbitals
#   "s3p2d2" → 3 + 6 + 10 = 19 orbitals
#   "s3p2d2f1" → 3 + 6 + 10 + 7 = 26 orbitals
#
# Users MUST ensure these definitions match the basis sets specified in their
# OpenMX .dat input files.  The values below reflect a commonly used set of
# medium-accuracy OpenMX PAO bases; adjust as needed.

def _idx(n):
    """Return consecutive orbital indices [0, 1, ..., n-1]."""
    return np.arange(n, dtype=np.int32)


# ------------------------------------------------------------------
# nao_max = 14
# ------------------------------------------------------------------
# Orbital counts per element (row-by-row):
#   H–He  (Z=1–2):   5, 2
#   Li–Be (Z=3–4):   6, 6          (s3p1)
#   B–F   (Z=5–9):   13            (s2p2d1)
#   Ne    (Z=10):    5             (s2p1)
#   Na–Ar (Z=11–18): 14            (s3p2d1)
#   K–Kr  (Z=19–36): 14            (s3p2d1)
#   Rb–Xe (Z=37–54): 14            (s3p2d1)
#   Cs–Rn (Z=55–86): 14            (s3p2d1)
_nao14 = {
    # Period 1
    1: 5,   # H   s2p1
    2: 2,   # He  s2
    # Period 2
    3: 6,   # Li  s3p1
    4: 6,   # Be  s3p1
    5: 13,  # B   s2p2d1
    6: 13,  # C   s2p2d1
    7: 13,  # N   s2p2d1
    8: 13,  # O   s2p2d1
    9: 13,  # F   s2p2d1
    10: 5,  # Ne  s2p1
    # Period 3
    11: 14, # Na  s3p2d1
    12: 14, # Mg  s3p2d1
    13: 14, # Al  s3p2d1
    14: 14, # Si  s3p2d1
    15: 14, # P   s3p2d1
    16: 14, # S   s3p2d1
    17: 14, # Cl  s3p2d1
    18: 5,  # Ar  s2p1
    # Period 4 (K–Kr)
    19: 14, # K   s3p2d1
    20: 14, # Ca  s3p2d1
    21: 14, # Sc  s3p2d1
    22: 14, # Ti  s3p2d1
    23: 14, # V   s3p2d1
    24: 14, # Cr  s3p2d1
    25: 14, # Mn  s3p2d1
    26: 14, # Fe  s3p2d1
    27: 14, # Co  s3p2d1
    28: 14, # Ni  s3p2d1
    29: 14, # Cu  s3p2d1
    30: 14, # Zn  s3p2d1
    31: 14, # Ga  s3p2d1
    32: 14, # Ge  s3p2d1
    33: 14, # As  s3p2d1
    34: 14, # Se  s3p2d1
    35: 14, # Br  s3p2d1
    36: 5,  # Kr  s2p1
    # Period 5 (Rb–Xe)
    37: 14, # Rb  s3p2d1
    38: 14, # Sr  s3p2d1
    39: 14, # Y   s3p2d1
    40: 14, # Zr  s3p2d1
    41: 14, # Nb  s3p2d1
    42: 14, # Mo  s3p2d1
    43: 14, # Tc  s3p2d1
    44: 14, # Ru  s3p2d1
    45: 14, # Rh  s3p2d1
    46: 14, # Pd  s3p2d1
    47: 14, # Ag  s3p2d1
    48: 14, # Cd  s3p2d1
    49: 14, # In  s3p2d1
    50: 14, # Sn  s3p2d1
    51: 14, # Sb  s3p2d1
    52: 14, # Te  s3p2d1
    53: 14, # I   s3p2d1
    54: 5,  # Xe  s2p1
    # Period 6 (Cs–Rn)
    55: 14, # Cs  s3p2d1
    56: 14, # Ba  s3p2d1
    57: 14, # La  s3p2d1
    72: 14, # Hf  s3p2d1
    73: 14, # Ta  s3p2d1
    74: 14, # W   s3p2d1
    75: 14, # Re  s3p2d1
    76: 14, # Os  s3p2d1
    77: 14, # Ir  s3p2d1
    78: 14, # Pt  s3p2d1
    79: 14, # Au  s3p2d1
    80: 14, # Hg  s3p2d1
    81: 14, # Tl  s3p2d1
    82: 14, # Pb  s3p2d1
    83: 14, # Bi  s3p2d1
    84: 14, # Po  s3p2d1
    85: 14, # At  s3p2d1
    86: 5,  # Rn  s2p1
}
basis_def_14 = {Z: _idx(n) for Z, n in _nao14.items()}


# ------------------------------------------------------------------
# nao_max = 19
# ------------------------------------------------------------------
# Orbital counts per element:
#   H–He  (Z=1–2):   5, 2
#   Li–Ne (Z=3–10):  14  (s3p2d1)
#   Na–Ar (Z=11–18): 14  (s3p2d1)
#   K–Zn  (Z=19–30): 19  (s3p2d2 = 3+6+10)   ← 3d transition metals
#   Ga–Kr (Z=31–36): 14  (s3p2d1)
#   Rb–Cd (Z=37–48): 19  (s3p2d2)             ← 4d transition metals
#   In–Xe (Z=49–54): 14  (s3p2d1)
#   Cs–Rn (Z=55–86): 19  (s3p2d2)             ← 5d block / 6p block
_nao19 = dict(_nao14)   # start from nao_max=14 entries …
_nao19.update({
    # 3d transition metals
    19: 14, 20: 14,
    21: 19, 22: 19, 23: 19, 24: 19, 25: 19,
    26: 19, 27: 19, 28: 19, 29: 19, 30: 19,
    31: 14, 32: 14, 33: 14, 34: 14, 35: 14, 36: 5,
    # 4d transition metals
    37: 14, 38: 14,
    39: 19, 40: 19, 41: 19, 42: 19, 43: 19,
    44: 19, 45: 19, 46: 19, 47: 19, 48: 19,
    49: 14, 50: 14, 51: 14, 52: 14, 53: 14, 54: 5,
    # 5d transition metals
    55: 14, 56: 14, 57: 14,
    72: 19, 73: 19, 74: 19, 75: 19, 76: 19,
    77: 19, 78: 19, 79: 19, 80: 19,
    81: 14, 82: 14, 83: 14, 84: 14, 85: 14, 86: 5,
})
basis_def_19 = {Z: _idx(n) for Z, n in _nao19.items()}


# ------------------------------------------------------------------
# nao_max = 26
# ------------------------------------------------------------------
# Orbital counts per element:
#   H–He  (Z=1–2):   5, 2
#   Li–Ne (Z=3–10):  14  (s3p2d1)
#   Na–Ar (Z=11–18): 14  (s3p2d1)
#   K–Zn  (Z=19–30): 19  (s3p2d2)
#   Ga–Kr (Z=31–36): 14  (s3p2d1)
#   Rb–Cd (Z=37–48): 19  (s3p2d2)
#   In–Xe (Z=49–54): 14  (s3p2d1)
#   Cs–La (Z=55–57): 26  (s3p2d2f1 = 3+6+10+7)
#   Hf–Hg (Z=72–80): 26  (s3p2d2f1)
#   Tl–Rn (Z=81–86): 14  (s3p2d1)
_nao26 = dict(_nao19)
_nao26.update({
    55: 26, 56: 26, 57: 26,          # Cs, Ba, La
    72: 26, 73: 26, 74: 26, 75: 26,  # Hf, Ta, W, Re
    76: 26, 77: 26, 78: 26, 79: 26,  # Os, Ir, Pt, Au
    80: 26,                           # Hg
    81: 14, 82: 14, 83: 14,           # Tl, Pb, Bi
    84: 14, 85: 14, 86: 5,            # Po, At, Rn
})
basis_def_26 = {Z: _idx(n) for Z, n in _nao26.items()}
