import pytest

from research_rust_groupwise import RustGroupwiseQuantizer


def test_output_shape_pads_odd_rows_to_even_packed_groups():
    assert RustGroupwiseQuantizer.output_shape(3, 5, 4) == (12, 3, 2)


@pytest.mark.parametrize("rows,cols,group_size", [
    (0, 5, 4),
    (3, 0, 4),
    (3, 5, 1),
    (3, 5, 3),
    (True, 5, 4),
    (3, 5, True),
])
def test_output_shape_rejects_invalid_dimensions(rows, cols, group_size):
    with pytest.raises(ValueError):
        RustGroupwiseQuantizer.output_shape(rows, cols, group_size)
