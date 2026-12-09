from pathlib import Path

import pytest


def test_paired_lap_times_require_the_same_clean_track_and_seed(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "experimentos/ritmo_ppo"))
    from analisis import expected_keys, summarize

    rows = []
    for condition, agent, seed, track in expected_keys():
        # En la pista 200 solo coincide una réplica sin incidentes. El padre recorre
        # las mismas pistas una única vez y no constituye una cuarta réplica.
        failure = agent == "recta" and track == 200 and seed == 43
        locked = agent == "uniforme" and track == 200 and seed == 44
        seconds = 40 if agent == "recta" else 42
        if track == 200 and agent == "recta":
            seconds = 32
        rows.append(
            {
                "condicion": condition,
                "agent": agent,
                "semilla_ppo": str(seed),
                "circuit_seed": str(track),
                "lap_complete": str(not failure),
                "lap_time_seconds": "" if failure else str(seconds),
                "off_track_steps": str(int(failure)),
                "wheel_lock_steps": str(int(locked)),
                "termination_reason": "off_track" if failure else "lap_complete",
            }
        )
    nominal = summarize(rows)["nominal"]
    assert nominal["base"]["episodios"] == 25
    assert nominal["recta"]["completas"] == 74
    assert nominal["uniforme"]["completas"] == 75
    assert nominal["uniforme"]["sin_incidentes"] == 74
    result = nominal["tiempos_pareados"]
    assert result["pares"] == 73
    assert result["excluidos"] == 2
    assert result["ganancia_s"] == pytest.approx((72 * 2 + 10) / 73)
    assert result["por_semilla"][42]["pares"] == 25
    with pytest.raises(ValueError, match="duplicado"):
        summarize([*rows, rows[0]])
    with pytest.raises(ValueError, match="protocolo"):
        summarize(rows[1:])
