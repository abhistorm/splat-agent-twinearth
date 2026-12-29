import numpy as np

from splat_agent.lowlight import (classify_light, experiment_matrix,
                                  point_cloud_metrics, pose_recovery_gate,
                                  recommend_route)


def test_daylight_stays_rgb():
    assert recommend_route("normal light", "sunlight")["route"] == "RGB"


def test_dark_halogen_uses_rgb_nir():
    assert recommend_route("dark", "halogen")["route"] == "RGB+NIR"


def test_dark_led_warns_about_missing_nir():
    out = recommend_route("dark", "LED")
    assert "little NIR" in out["route"]


def test_matrix_covers_three_routes_without_rendering_metrics():
    rows = experiment_matrix()
    assert {r["route"] for r in rows} == {"RGB", "NIR", "RGB+NIR"}
    assert all("not recorded" in r["rendering_metrics"] for r in rows)
    assert all(r["brightening"].startswith("none") for r in rows)


def test_identical_cloud_scores_perfectly():
    rng = np.random.default_rng(0)
    cloud = rng.normal(size=(500, 3)) * 0.1
    m = point_cloud_metrics(cloud, cloud.copy(), threshold=0.02)
    assert m["f_score_at_threshold"] == 1.0
    assert m["chamfer"] == 0.0


def test_empty_cloud_is_no_3d():
    m = point_cloud_metrics(np.zeros((10, 3)), np.zeros((0, 3)))
    assert m["verdict"] == "no 3D"


def test_pose_gate_and_light_bands():
    assert pose_recovery_gate(0, 40)["verdict"].startswith("no 3D")
    assert classify_light(120) == "normal light"
    assert classify_light(10) == "dark"
