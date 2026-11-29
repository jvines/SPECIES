"""read_mode="odr" is not implemented (the parser runs linregress); the
setting must say so rather than silently change method."""
import warnings

import pytest

from species.config import Settings


def test_odr_warns():
    with pytest.warns(UserWarning, match="not implemented"):
        Settings(read_mode="odr")


@pytest.mark.parametrize("mode", ["linearregression", "moog"])
def test_other_modes_silent(mode):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        Settings(read_mode=mode)
