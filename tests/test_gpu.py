import cv2
import numpy as np
import pytest
from test_sfm import look_at

import gpu
import mesh

CENTRE = np.array([0, 0, 50.0])
K = np.array([[800.0, 0, 320], [0, 800, 240], [0, 0, 1]])


@pytest.fixture
def scene():
    rng = np.random.default_rng(0)
    cams = [look_at(CENTRE + 400 * np.array([np.cos(a) * 0.9, np.sin(a) * 0.9, 0.45]), CENTRE) for a in np.linspace(0, 2 * np.pi, 12, endpoint=False)]
    images = [cv2.GaussianBlur(rng.integers(0, 256, (480, 640, 3), np.uint8), (0, 0), 3) for _ in cams]
    u = rng.normal(size=(20000, 3))
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    yield cams, images, CENTRE + 50 * u, u
    gpu.enable(False)


@pytest.fixture
def card():
    if gpu.device() is None:
        pytest.skip("no OpenCL graphics card (or the GPU add-on is not installed)")
    gpu.enable(True)
    assert gpu.on()


def test_refine_spread_matches_cpu(scene, card):
    cams, images, surf, nrm = scene
    views = list(range(len(cams)))
    centres = {i: -cams[i][0].T @ cams[i][1] for i in views}
    ks = [K] * len(cams)
    s_cpu, m_cpu = mesh._spread(surf, surf[::4], nrm[::4], 2.0, views, cams, ks, images, centres)
    s_gpu, m_gpu = gpu.Refiner(images, cams, ks, views, mesh.DEPTHS).spread(surf, surf[::4], nrm[::4], 2.0)
    assert np.mean(s_cpu == s_gpu) > 0.995  # same photos see each voxel (a few differ by float rounding at an edge)
    both = ~np.isnan(m_cpu) & ~np.isnan(m_gpu)
    assert np.mean(np.isnan(m_cpu) == np.isnan(m_gpu)) > 0.995 and np.median(np.abs(m_cpu - m_gpu)[both]) < 0.5  # NaN: no photo sees it


def test_painting_matches_cpu(scene, card):
    cams, images, surf, nrm = scene

    def get_image(i):
        return images[i], K

    c_gpu, seen_gpu = mesh.colour_points(surf, nrm, cams, get_image, surf, 2.0)
    gpu.enable(False)
    c_cpu, seen_cpu = mesh.colour_points(surf, nrm, cams, get_image, surf, 2.0)
    assert np.mean(seen_cpu == seen_gpu) > 0.999
    assert np.percentile(np.abs(c_cpu - c_gpu)[seen_cpu & seen_gpu], 99) < 2  # grey levels


def test_no_card_falls_back_to_cpu(scene, monkeypatch):
    cams, images, surf, nrm = scene
    monkeypatch.setattr(gpu, "device", lambda: None)
    monkeypatch.setattr(gpu, "_state", None)
    gpu.enable(True)
    assert not gpu.on() and "no OpenCL" in gpu.problem
    c, seen = mesh.colour_points(surf, nrm, cams, lambda i: (images[i], K), surf, 2.0)
    assert seen.mean() > 0.5
