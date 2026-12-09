"""Reconstruye los recuentos e intervalos del experimento a partir de sus episodios."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from statistics import fmean

import numpy as np
from protocolo import EXTRA_TEST, ORIGINAL_TEST, SEEDS, VARIANTS

type EpisodeKey = tuple[str, str, int, int]


def expected_keys() -> set[EpisodeKey]:
    keys = set()
    for variant in ("base", *VARIANTS):
        for seed in SEEDS[:1] if variant == "base" else SEEDS:
            for circuit in ORIGINAL_TEST + EXTRA_TEST:
                keys.add(("nominal", variant, seed, circuit))
                if circuit in ORIGINAL_TEST and seed == SEEDS[0]:
                    keys.add(("agarre-85", variant, seed, circuit))
    return keys


def incident_free(row):
    return (
        row["lap_complete"] == "True"
        and int(row["off_track_steps"]) == 0
        and int(row["wheel_lock_steps"]) == 0
    )


def outcomes(rows):
    return {
        "episodios": len(rows),
        "completas": sum(r["lap_complete"] == "True" for r in rows),
        "sin_incidentes": sum(map(incident_free, rows)),
        "con_incidente": sum(
            int(r["off_track_steps"]) > 0 or int(r["wheel_lock_steps"]) > 0 for r in rows
        ),
        "con_salida": sum(int(r["off_track_steps"]) > 0 for r in rows),
        "con_bloqueo": sum(int(r["wheel_lock_steps"]) > 0 for r in rows),
        "finales": dict(Counter(r["termination_reason"] for r in rows)),
    }


def paired_times(episodes, circuits, variants=VARIANTS):
    times_by_seed = {}
    # Cada fila es una pista. Remuestrearla entera conserva los pares y las tres réplicas.
    totals = np.zeros((len(circuits), 2))
    for seed in SEEDS:
        times = []
        for i, circuit in enumerate(circuits):
            pair = [
                episodes["nominal", v, SEEDS[0] if v == "base" else seed, circuit] for v in variants
            ]
            if all(map(incident_free, pair)):
                a, b = (float(r["lap_time_seconds"]) for r in pair)
                times.append((a, b))
                totals[i] += (a - b, 1)
        times_by_seed[seed] = {
            "pares": len(times),
            variants[0] + "_s": fmean(a for a, _ in times) if times else None,
            variants[1] + "_s": fmean(b for _, b in times) if times else None,
            "ganancia_s": fmean(a - b for a, b in times) if times else None,
        }
    gain, count = totals.sum(axis=0)
    interval = None
    if count:
        rng = np.random.default_rng(252)
        indices = rng.integers(len(circuits), size=(10_000, len(circuits)))
        gains, counts = totals[indices].sum(axis=1).T
        valid = counts > 0
        interval = np.percentile(gains[valid] / counts[valid], [2.5, 97.5]).tolist()
    return {
        "por_semilla": times_by_seed,
        "pares": int(count),
        "excluidos": len(circuits) * len(SEEDS) - int(count),
        "ganancia_s": gain / count if count else None,
        "intervalo_95_por_pista_s": interval,
    }


def summarize(rows):
    episodes = {}
    for row in rows:
        key = row["condicion"], row["agent"], int(row["semilla_ppo"]), int(row["circuit_seed"])
        if key in episodes:
            raise ValueError(f"Episodio duplicado: {key}")
        episodes[key] = row
    if set(episodes) != expected_keys():
        raise ValueError("Las políticas, pistas o condiciones no coinciden con el protocolo.")
    result = {}
    for group, condition, circuits in (
        ("nominal", "nominal", ORIGINAL_TEST + EXTRA_TEST),
        ("reservadas", "nominal", ORIGINAL_TEST),
        ("adicionales", "nominal", EXTRA_TEST),
        ("agarre_85", "agarre-85", ORIGINAL_TEST),
    ):
        result[group] = {}
        for variant in ("base", *VARIANTS):
            selected = [
                r
                for (c, v, _, track), r in episodes.items()
                if c == condition and v == variant and track in circuits
            ]
            result[group][variant] = outcomes(selected)
        if condition == "nominal":
            result[group]["tiempos_pareados"] = paired_times(episodes, circuits)
            if group == "nominal":
                result[group]["frente_al_padre"] = {
                    v: paired_times(episodes, circuits, ("base", v)) for v in VARIANTS
                }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("origen", type=Path, help="CSV consolidado o directorio de la corrida")
    parser.add_argument("--guardar-csv", type=Path, help="Guardar las filas en un archivo nuevo")
    args = parser.parse_args()
    files = (
        sorted((args.origen / "evaluacion").glob("*/episodios.csv"))
        if args.origen.is_dir()
        else [args.origen]
    )
    rows = []
    for path in files:
        with path.open(newline="", encoding="utf-8") as stream:
            rows.extend(csv.DictReader(stream))
    summary = summarize(rows)
    if args.guardar_csv is not None:
        with args.guardar_csv.open("x", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    print(json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
