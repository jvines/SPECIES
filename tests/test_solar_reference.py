"""Every ion in the abundance line list has a solar reference, so [X/H] is
never A(X) - 0 (Li was added to lines_ab.dat without one), and ion names
map to their element (vanadium, 'VI', used to map to '')."""
from pathlib import Path

import pytest

from species.abundances import _ion_to_element
from species.data.solar import ELEMENTS, SOLAR_ABUNDANCE

LINES_AB = Path(__file__).resolve().parents[1] / "src/species/data/linelists/lines_ab.dat"


@pytest.mark.parametrize("ion,el", [("NaI", "Na"), ("TiII", "Ti"), ("FeII", "Fe"),
                                    ("VI", "V"), ("VII", "V"), ("LiI", "Li"),
                                    ("YII", "Y"), ("BaII", "Ba")])
def test_ion_to_element(ion, el):
    assert _ion_to_element(ion) == el


def test_every_linelist_ion_has_a_solar_value():
    ions = set()
    for row in LINES_AB.read_text().splitlines():
        cols = row.split()
        if len(cols) >= 4 and cols[0][0].isdigit():
            ions.add(cols[3])
    assert ions, "no ions parsed from lines_ab.dat"
    missing = sorted(i for i in ions if _ion_to_element(i) not in SOLAR_ABUNDANCE)
    assert not missing, missing


def test_li_on_the_asplund_2009_photospheric_scale():
    assert SOLAR_ABUNDANCE["Li"] == pytest.approx(1.05)
    assert ELEMENTS["Li"] == 3.0
