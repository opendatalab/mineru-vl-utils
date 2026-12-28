import pytest

from mineru_vl_utils.post_process.otsl2html import convert_otsl_to_html


@pytest.mark.parametrize("prefix", ["", "<nl>", "<nl><nl>"])
@pytest.mark.parametrize("separator", ["<nl>", "<nl><nl>", "<nl>\n<nl><nl>"])
def test_redundant_row_breaks_keep_cells_aligned(prefix, separator):
    source = prefix + "<fcel>A" + separator + "<fcel>B<fcel>C"
    assert convert_otsl_to_html(source) == (
        "<table><tr><td>A</td><td></td></tr><tr><td>B</td><td>C</td></tr></table>"
    )


def test_repeated_breaks_preserve_merged_cells_and_literal_text():
    source = "<fcel>A & B<lcel><nl><nl><fcel>C<ecel><nl>"
    assert convert_otsl_to_html(source) == (
        '<table><tr><td colspan="2">A &amp; B</td></tr><tr><td>C</td><td></td></tr></table>'
    )
