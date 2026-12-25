import cv2
import numpy as np
import pytest

import mat


@pytest.mark.parametrize("paper,pages", [("A4", 8), ("Letter", 8), ("A3", 4), ("A1", 1)])
def test_tiles_cover_the_mat_on_square_edges(paper, pages):
    lay = mat.layout(paper)
    assert lay["pages"] == pages
    cover = np.zeros((mat.SQUARES, mat.SQUARES), int)
    for t in lay["tiles"]:
        assert all(isinstance(t[k], int) for k in ("sx0", "sy0", "sx1", "sy1"))  # seams fall on square edges
        cover[t["sy0"]:t["sy1"], t["sx0"]:t["sx1"]] += 1
        w, h = lay["page_mm"]
        assert (t["sx1"] - t["sx0"]) * mat.SQUARE_MM <= w - 2 * lay["margin"]
        assert (t["sy1"] - t["sy0"]) * mat.SQUARE_MM + mat.STRIP_MM <= h - 2 * lay["margin"]
    assert np.all(cover == 1)  # every square printed exactly once: 500 x 500 mm


def test_custom_paper_and_bad_input():
    assert mat.layout("500x500", 3)["single"]
    with pytest.raises(ValueError):
        mat.layout("50x50")
    with pytest.raises(ValueError):
        mat.layout("A4", margin=1)


def test_pdf_is_written(tmp_path):
    data, lay = mat.make_pdf("A4", 8, tmp_path / "m.pdf")
    assert data.startswith(b"%PDF-") and data.rstrip().endswith(b"%%EOF")
    assert data.count(b"/Type /Page ") + data.count(b"/Type /Page\n") + data.count(b"/Type /Page>") >= 1
    assert (tmp_path / "m.pdf").read_bytes() == data
    assert lay["pages"] == 8


def test_half_hidden_mat_is_still_detected():
    img = mat.render_board(3.0)
    half = img.shape[1] // 2
    img[:, :half] = 128  # the item and the table cover the left half
    img = cv2.copyMakeBorder(img, 60, 60, 60, 60, cv2.BORDER_CONSTANT, value=255)
    ids, xy = mat.detect(img)
    assert len(ids) >= 20
    cols = ids % mat.CORNERS_PER_ROW
    assert np.all(cols >= 4)  # only corners from the visible half
    expect = mat.corner_board_xy(ids) * 3.0 + 60
    assert np.abs(xy - expect).max() < 2.0


def test_align_recovers_scale_and_floor():
    rng = np.random.default_rng(0)
    ids = np.arange(81)
    world = mat.board_to_world(mat.corner_board_xy(ids))
    a = rng.normal(size=3)
    r = cv2.Rodrigues(a)[0]
    model = (world @ r.T + [5, -3, 7]) / 37.0 + rng.normal(scale=0.002, size=world.shape)
    al = mat.align(dict(zip(ids.tolist(), model)))
    assert al["scale"] == pytest.approx(37.0, rel=0.01)
    back = al["scale"] * model @ al["R"].T + al["t"]
    assert np.abs(back - world).max() < 1.0
