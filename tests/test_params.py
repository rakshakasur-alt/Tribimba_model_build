import params


def test_stock_settings_are_the_old_presets():
    for q, (px, vox, tex) in params.QUALITY.items():
        p = params.resolve(q)
        assert (p["photo_px"], p["voxels"], p["texture"], p["max_faces"]) == (px, vox, tex, params.MAX_FACES[q])
        assert (p["depth_px"], p["depth_planes"], p["depth_views"]) == params.DEPTH[q]
        assert p["ratio"] == 0.8 and p["refine_focal"] == "auto"


def test_overrides_change_only_their_key_and_stay_in_range():
    stock = params.resolve("normal")
    p = params.resolve("normal", {"voxels": "300", "ratio": 5, "refine_focal": "bogus", "nope": 1, "texture": None})
    assert p["voxels"] == 300 and p["ratio"] == 0.95 and p["refine_focal"] == "auto"
    assert {k for k in p if p[k] != stock[k]} == {"voxels", "ratio"}
    assert params.step(6, p)["voxels"] == 300 and "ratio" not in params.step(6, p)
