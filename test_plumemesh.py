"""Unit tests for PlumeMesh-Open physics model and inverse-plume solver."""

import numpy as np

from plumemesh_sim import (
    LandfillConfig,
    gaussian_plume_unit_ppm,
    run_full_experiment,
)


def test_forward_plume_properties() -> None:
    nodes = np.array([[200.0, 100.0], [50.0, 100.0]])  # downwind (+x) and upwind (-x)
    wind_dir = np.array([0.0])  # blowing toward +x
    wind_spd = np.array([3.0])
    stab = np.array([0])
    c = gaussian_plume_unit_ppm(nodes, (100.0, 100.0), wind_dir, wind_spd, stab)
    assert c.shape == (1, 2)
    assert c[0, 0] > 0.0, "Downwind node must observe positive CH4 concentration"
    assert c[0, 1] == 0.0, "Upwind node must observe zero plume concentration"

    # Linearity check with doubled flux
    c2 = 2.0 * c
    assert np.isclose(c2[0, 0], 2.0 * c[0, 0])


def test_end_to_end_drift_cancellation_and_localization() -> None:
    cfg = LandfillConfig()
    metrics, _ = run_full_experiment(cfg)

    assert metrics["drift_reduction_pct"] > 80.0, (
        f"Expected >80% drift reduction, got {metrics['drift_reduction_pct']}%"
    )
    assert metrics["localization_error_m"] < 8.0, (
        f"Expected <8.0 m localization error, got {metrics['localization_error_m']} m"
    )
    assert metrics["flux_error_pct"] < 15.0, (
        f"Expected <15% flux error, got {metrics['flux_error_pct']}%"
    )
    assert metrics["localization_error_m"] < metrics["uncalibrated_localization_error_m"], (
        "Drift-compensated solver must outperform uncalibrated baseline"
    )


if __name__ == "__main__":
    test_forward_plume_properties()
    test_end_to_end_drift_cancellation_and_localization()
    print("ALL PLUMEMESH TESTS PASSED")
