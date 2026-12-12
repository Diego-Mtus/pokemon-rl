import os
import random
from typing import Callable, List
import torch
from poke_env.player import Player
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CallbackList, CheckpointCallback
from agents.greedy_player import MaxDamagePlayer
from agents.rl_player import FrozenRLPlayer
from env.pokemon_env import make_gym_env

torch.set_num_threads(2)


def linear_schedule(initial_value: float, final_value: float = 2e-5) -> Callable[[float], float]:
    def func(progress_remaining: float) -> float:
        return final_value + progress_remaining * (initial_value - final_value)
    return func


class CleanBattlesCallback(BaseCallback):
    def __init__(self, opponents: List[Player], clean_freq: int = 20_000, verbose: int = 0):
        super().__init__(verbose)
        self.opponents = opponents
        self.clean_freq = clean_freq

    @staticmethod
    def _purge_finished(player_or_env) -> None:
        for attr in ("_battles", "battles"):
            battles_dict = getattr(player_or_env, attr, None)
            if isinstance(battles_dict, dict):
                finished_tags = [
                    tag for tag, b in battles_dict.items()
                    if getattr(b, "finished", False)
                ]
                for tag in finished_tags:
                    del battles_dict[tag]

    def _on_step(self) -> bool:
        if self.n_calls % self.clean_freq == 0:
            try:
                for opp in self.opponents:
                    self._purge_finished(opp)
                raw_env = self.training_env.envs[0].unwrapped.env  # type: ignore[attr-defined]
                self._purge_finished(raw_env)
                if hasattr(raw_env, "agent1"):
                    self._purge_finished(raw_env.agent1)
            except Exception:
                pass
        return True


def main():
    os.makedirs("models", exist_ok=True)
    os.makedirs("models/checkpoints", exist_ok=True)
    os.makedirs("logs_tensorboard", exist_ok=True)

    battle_format = "gen9randombattle"
    base_model_path = "models/ppo_phase1_greedy"

    # Oponentes antiguos para evitar olvidar estrategias previas
    greedy_opp = MaxDamagePlayer(battle_format=battle_format, log_level=40)
    base_rl_opp = FrozenRLPlayer(model_path=base_model_path, battle_format=battle_format, log_level=40)

    
    init_env = make_gym_env(opponent=greedy_opp, battle_format=battle_format)
    model = PPO.load(
        base_model_path,
        env=init_env,
        device="cpu",
        custom_objects={"learning_rate": linear_schedule(1.2e-4, 2e-5)},
    )
    model.ent_coef = 0.005
    init_env.close()

    # 4 ciclos de mejora (500k pasos por ciclo = 2,000,000 pasos)
    # En cada ciclo repartimos el entrenamiento: 40% vs Greedy + 60% vs RL selfplay
    pool_paths = [base_model_path]
    steps_per_cycle = 500_000

    for cycle in range(1, 5):
        print(f"\nCICLO {cycle}/4 {len(pool_paths)}")

        # Primero 200k pasos contra greedy para reforzar precisión y evitar olvidar estrategias previas
        env_anchor = make_gym_env(opponent=greedy_opp, battle_format=battle_format)
        model.set_env(env_anchor)
        model.learn(
            total_timesteps=200_000,
            reset_num_timesteps=False,
            tb_log_name=f"FSP_Cycle{cycle}_AnchorGreedy",
            callback=CleanBattlesCallback([greedy_opp], clean_freq=20_000),
        )
        env_anchor.close()

        # 300k pasos restantes repartidos entre los RL selfplay previos (60% del ciclo)
        steps_per_opp = 300_000 // len(pool_paths)
        for idx, opp_path in enumerate(pool_paths):
            print(f"  -> Enfrentando a RL [{idx+1}/{len(pool_paths)}]: {opp_path}")
            rl_opp = FrozenRLPlayer(model_path=opp_path, battle_format=battle_format, log_level=40)
            env_rl = make_gym_env(opponent=rl_opp, battle_format=battle_format)
            model.set_env(env_rl)
            model.learn(
                total_timesteps=steps_per_opp,
                reset_num_timesteps=False,
                tb_log_name=f"FSP_Cycle{cycle}_Pool_{idx}",
                callback=CleanBattlesCallback([rl_opp], clean_freq=20_000),
            )
            env_rl.close()

        cycle_model_path = f"models/ppo_fsp_cycle{cycle}"
        model.save(cycle_model_path)
        pool_paths.append(cycle_model_path)

    # Pulido final contra Greedy (200k pasos) con entropía baja
    print("\nPULIDO FINAL")
    model.ent_coef = 0.002
    env_final = make_gym_env(opponent=greedy_opp, battle_format=battle_format)
    model.set_env(env_final)
    model.learn(
        total_timesteps=200_000,
        reset_num_timesteps=False,
        tb_log_name="FSP_Final_Polish",
        callback=CleanBattlesCallback([greedy_opp], clean_freq=20_000),
    )
    env_final.close()

    # Guardamos como el nuevo campeón v2 para poder compararlos
    model.save("models/ppo_final_champion_v2")
    print("\nEntrenamiento FSP completado. Guardado en 'models/ppo_final_champion_v2.zip'")


if __name__ == "__main__":
    main()