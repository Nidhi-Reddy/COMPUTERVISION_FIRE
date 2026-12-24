import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from firevision import weather, temporal, firms
from firevision.metrics import evaluate, best_thresholds


def test_weather_shapes_and_determinism():
    img = (np.random.default_rng(0).random((120, 160, 3)) * 255).astype(np.uint8)
    for c in weather.CONDITIONS:
        a, b = weather.apply(img, c, seed=5), weather.apply(img, c, seed=5)
        assert a.shape == img.shape and a.dtype == np.uint8 and np.array_equal(a, b)
    assert weather.apply(img, "night", 1).mean() < img.mean()          # night darkens
    assert weather.apply(img, "fog", 1).std() < img.std() + 1           # fog lowers contrast


def test_kofn_suppresses_single_flicker():
    s = [0, 0, 0.9, 0, 0, 0.9, 0.9, 0]
    assert not temporal.alerts(s, "kofn", 0.5, k=2, n=3)[:5].any()
    assert temporal.alerts(s, "kofn", 0.5, k=2, n=3)[6]
    assert temporal.alerts(s, "single", 0.5)[2]


def test_firms_bbox_and_distance():
    w, s, e, n = firms.bbox(11.4, 76.7, 10)
    assert w < 76.7 < e and s < 11.4 < n
    assert abs(firms.haversine_km(11.4, 76.7, 11.4 + 10 / 111.0, 76.7) - 10) < 0.2


def test_metrics_perfect():
    y = np.array([[1, 0], [0, 1], [0, 0], [1, 1]])
    p = y.astype(float)
    th = best_thresholds(y, p); m = evaluate(y, p, th)
    assert m["mAP"] == 1.0 and m["exact_match_acc"] == 1.0 and m["false_alarm_rate"] == 0.0
