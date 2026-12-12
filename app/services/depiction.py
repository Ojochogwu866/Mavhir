"""2D layout of a molecule for drawing: atom positions, bonds and ring centres, from RDKit."""

from typing import Any, Dict, Optional

from rdkit import Chem
from rdkit.Chem import rdDepictor

MAX_HEAVY_ATOMS = 120


def depict(smiles: str) -> Optional[Dict[str, Any]]:
    """Return the layout of a SMILES string, or None if it can't be parsed or is too large to draw."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or mol.GetNumHeavyAtoms() == 0 or mol.GetNumHeavyAtoms() > MAX_HEAVY_ATOMS:
        return None
    Chem.Kekulize(mol, clearAromaticFlags=True)
    rdDepictor.SetPreferCoordGen(True)
    rdDepictor.Compute2DCoords(mol)
    pos = mol.GetConformer().GetPositions()

    rings = [list(r) for r in mol.GetRingInfo().AtomRings() if len(r) <= 8]
    centres = [
        {"x": round(sum(pos[i][0] for i in r) / len(r), 3), "y": round(sum(pos[i][1] for i in r) / len(r), 3)}
        for r in rings
    ]

    atoms = [
        {
            "element": a.GetSymbol(),
            "x": round(pos[a.GetIdx()][0], 3),
            "y": round(pos[a.GetIdx()][1], 3),
            "charge": a.GetFormalCharge(),
            "hydrogens": a.GetTotalNumHs(),
        }
        for a in mol.GetAtoms()
    ]

    bonds = []
    for b in mol.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        ring = next((k for k, r in enumerate(rings) if i in r and j in r), None)
        bonds.append({"from": i, "to": j, "order": int(b.GetBondTypeAsDouble()), "ring": ring})

    return {"atoms": atoms, "bonds": bonds, "rings": centres}
