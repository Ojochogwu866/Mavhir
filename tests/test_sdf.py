"""SDF parsing keeps every record in file order, with its name, including ones that can't be read."""

from rdkit import Chem

from app.api.predict import _parse_sdf_content


def block(smiles, name):
    mol = Chem.MolFromSmiles(smiles)
    mol.SetProp("_Name", name)
    return Chem.MolToMolBlock(mol) + "$$$$\n"


def test_parse_keeps_names_order_and_unreadable_records():
    broken = "broken\n\n\n  1  0  0  0  0  0  0  0  0  0999 V2000\nnot an atom line\nM  END\n$$$$\n"
    content = block("CCO", "Ethanol") + broken + block("CC(=O)O", "Acetic acid")
    parsed = _parse_sdf_content(content)
    assert [name for _, name in parsed] == ["Ethanol", "compound_2", "Acetic acid"]
    assert parsed[0][0] == "CCO" and parsed[1][0] is None and parsed[2][0] == "CC(=O)O"


def test_unnamed_record_gets_its_position():
    mol = Chem.MolFromSmiles("C")
    parsed = _parse_sdf_content(Chem.MolToMolBlock(mol) + "$$$$\n")
    assert parsed == [("C", "compound_1")]
