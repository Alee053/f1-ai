"""Experimento pareado de PPO con dos umbrales de ritmo y un piloto inicial común."""

import argparse
import csv
import hashlib
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from protocolo import BUDGET, EXTRA_TEST, ORIGINAL_TEST, SEEDS, VARIANTS

from f1_ai.agents import SB3Agent
from f1_ai.artifacts import create_directory, provenance, write_json
from f1_ai.config import load_config
from f1_ai.environment import make_env
from f1_ai.evaluation import evaluate_episode
from f1_ai.training import create_model, load_model, train

HERE = Path(__file__).resolve().parent
PRESET = HERE.parents[1] / "configs/formula-road-learning-fast-cuda.toml"


def configuration(variant="uniforme", seed=42):
    config = load_config(PRESET)
    return replace(
        config,
        circuits=replace(config.circuits, test=ORIGINAL_TEST + EXTRA_TEST),
        ppo=replace(
            config.ppo,
            seed=seed,
            total_timesteps=BUDGET,
            device="cpu",
            vec_env="dummy",
            learning_straight_pace_m_s=24.0 if variant == "recta" else 0.0,
        ),
    )


def restore_weights(config, weights_path, directory):
    env = make_env(config.environment)
    try:
        torch.set_num_threads(config.ppo.torch_threads)
        model = create_model(config, env)
        with np.load(weights_path, allow_pickle=False) as arrays:
            model.policy.load_state_dict({k: torch.from_numpy(arrays[k]) for k in arrays})
        output = create_directory(directory)
        model.save(output / "model.zip")
        metadata = provenance(config, kind="ppo")
        metadata["weights_sha256"] = hashlib.sha256(weights_path.read_bytes()).hexdigest()
        write_json(output / "metadata.json", metadata)
    finally:
        env.close()


def evaluate(directory, variant, seed):
    config = configuration(variant, seed)
    name = "base" if variant == "base" else f"{variant}-{seed}"
    model_path = directory / name / "model.zip"
    model = load_model(model_path, config)
    if variant != "base" and (model.num_timesteps != BUDGET or model.seed != seed):
        raise ValueError(f"El modelo no corresponde al presupuesto o a la semilla de {name}.")
    agent = SB3Agent(model)
    nominal = config.environment
    conditions = [("nominal", nominal, config.circuits.test)]
    if seed == SEEDS[0]:
        low_grip = replace(
            nominal.formula, grip_coefficient=nominal.formula.grip_coefficient * 0.85
        )
        conditions.append(("agarre-85", replace(nominal, formula=low_grip), ORIGINAL_TEST))
    output = create_directory(directory / "evaluacion" / name)
    write_json(
        output / "modelo.json", {"sha256": hashlib.sha256(model_path.read_bytes()).hexdigest()}
    )
    with (output / "episodios.csv").open("x", newline="", encoding="utf-8") as stream:
        writer = None
        for condition, environment, circuits in conditions:
            for circuit in circuits:
                episode = evaluate_episode(environment, agent, circuit, agent_name=variant)
                episode.pop("wall_seconds")
                row = {"condicion": condition, "semilla_ppo": seed, **episode}
                if writer is None:
                    writer = csv.DictWriter(stream, fieldnames=list(row))
                    writer.writeheader()
                writer.writerow(row)
                stream.flush()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directorio", type=Path, required=True)
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("preparar", help="Reconstruir el PPO inicial desde sus tensores numéricos")
    sub.add_parser(
        "reproducir", help="Exportar la vuelta de validación del PPO Recta de semilla 42"
    )
    for action, choices in (("entrenar", VARIANTS), ("evaluar", ("base", *VARIANTS))):
        command = sub.add_parser(action)
        command.add_argument("variante", choices=choices)
        command.add_argument("semilla", type=int, choices=SEEDS)
    args = parser.parse_args()
    if args.action == "preparar":
        restore_weights(configuration(), HERE / "base.npz", args.directorio / "base")
    elif args.action == "reproducir":
        from f1_ai.replay import record_replay

        config = configuration("recta", 42)
        demo = args.directorio / "demostracion"
        restore_weights(config, HERE / "recta-42.npz", demo)
        record_replay(config, demo / "model.zip", demo / "vuelta-ppo.mp4", seed=100, camera="chase")
    elif args.action == "entrenar":
        train(
            configuration(args.variante, args.semilla),
            args.directorio / f"{args.variante}-{args.semilla}",
            initial_model=args.directorio / "base/model.zip",
        )
    elif args.variante == "base" and args.semilla != SEEDS[0]:
        parser.error("La base tiene una única semilla de entrenamiento (42).")
    else:
        evaluate(args.directorio, args.variante, args.semilla)


if __name__ == "__main__":
    main()
