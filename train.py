import os
from typing import Callable
from poke_env.player import RandomPlayer
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CallbackList, CheckpointCallback
from agents.greedy_player import MaxDamagePlayer
from agents.rl_player import FrozenRLPlayer
from env.pokemon_env import make_gym_env
import torch

torch.set_num_threads(2) # Para que se usen solo 2 hilos de CPU y no perder eficiencia por cambios de contexto

# Reducción lineal de la tasa de aprendizaje desde initial_value hasta final_value a lo largo del entrenamiento.
def linear_schedule(initial_value: float, final_value: float = 2.5e-5) -> Callable[[float], float]:
    
    def func(progress_remaining: float) -> float:
        return final_value + progress_remaining * (initial_value - final_value)
    return func


# Libera periódicamente el historial de batallas acumuladas en RAM
class CleanBattlesCallback(BaseCallback):

    def __init__(self, opponent, clean_freq: int = 20_000, verbose: int = 0):
        super().__init__(verbose)
        self.opponent = opponent
        self.clean_freq = clean_freq

    @staticmethod
    def _purge_finished(player_or_env) -> None:
        # En SinglesEnv los diccionarios internos suelen llamarse _battles o battles
        for attr in ("_battles", "battles"):
            battles_dict = getattr(player_or_env, attr, None)
            if isinstance(battles_dict, dict):
                finished_tags = [tag for tag, b in battles_dict.items() if getattr(b, "finished", False)]
                for tag in finished_tags:
                    del battles_dict[tag]

    def _on_step(self) -> bool:
        if self.n_calls % self.clean_freq == 0:
            try:
                self._purge_finished(self.opponent)
                raw_env = self.training_env.envs[0].unwrapped.env  # type: ignore[attr-defined]
                self._purge_finished(raw_env)
                if hasattr(raw_env, "agent1"):
                    self._purge_finished(raw_env.agent1)
            except Exception:
                pass
        return True

def make_callbacks(opponent, phase_prefix: str) -> CallbackList:
    checkpoint = CheckpointCallback(
        save_freq=250_000,
        save_path="./models/checkpoints/",
        name_prefix=phase_prefix,
    )
    cleaner = CleanBattlesCallback(opponent=opponent, clean_freq=20_000)
    return CallbackList([checkpoint, cleaner])


def main():
    os.makedirs("models", exist_ok=True)
    os.makedirs("models/checkpoints", exist_ok=True)
    os.makedirs("logs_tensorboard", exist_ok=True)

    battle_format = "gen9randombattle"

    # ------------------------------------------------------------------------
    # FASE 1A: Fundamentos contra RandomPlayer (400,000 pasos)
    # ------------------------------------------------------------------------
    print("\nFASE 1A: Entrenando PPO contra RandomPlayer (400k steps)")
    random_opp = RandomPlayer(battle_format=battle_format, log_level=40)
    env_random = make_gym_env(opponent=random_opp, battle_format=battle_format)

    model = PPO(
        policy="MlpPolicy",
        env=env_random,
        learning_rate=linear_schedule(2.5e-4, 2.5e-5),
        n_steps=2048,
        batch_size=128,
        n_epochs=10,
        gamma=0.99,
        ent_coef=0.015,
        policy_kwargs=dict(net_arch=[256, 256]),
        verbose=1,
        tensorboard_log="./logs_tensorboard/",
        device="cpu",
    )

    model.learn(
        total_timesteps=400_000,
        tb_log_name="PPO_1_vs_Random",
        callback=make_callbacks(random_opp, "ppo_p1_random"),
    )
    model.save("models/ppo_phase1_random")
    env_random.close()

    # ------------------------------------------------------------------------
    # FASE 1B: Aprender contra agente Greedy (1,600,000 pasos)
    # ------------------------------------------------------------------------
    print("\nFASE 1B: Entrenando PPO contra MaxDamagePlayer (1.6M steps)")
    greedy_opp = MaxDamagePlayer(battle_format=battle_format, log_level=40)
    env_greedy = make_gym_env(opponent=greedy_opp, battle_format=battle_format)

    model.ent_coef = 0.008
    model.set_env(env_greedy)
    model.learn(
        total_timesteps=1_600_000,
        reset_num_timesteps=False,
        tb_log_name="PPO_2_vs_Greedy",
        callback=make_callbacks(greedy_opp, "ppo_p1_greedy"),
    )
    model.save("models/ppo_phase1_greedy")
    env_greedy.close()

    # ------------------------------------------------------------------------
    # FASE 2: Self-Play Iterativo (8 Generaciones x 800k = 6,400,000 pasos)
    # ------------------------------------------------------------------------
    n_generations = 8
    steps_per_gen = 800_000
    prev_model_path = "models/ppo_phase1_greedy"

    model.ent_coef = 0.004

    for gen in range(1, n_generations + 1):
        print(f"\nFASE 2 (Self-Play Gen {gen}/{n_generations}): vs {prev_model_path}")
        frozen_opp = FrozenRLPlayer(
            model_path=prev_model_path,
            battle_format=battle_format,
            log_level=40,
        )
        env_selfplay = make_gym_env(opponent=frozen_opp, battle_format=battle_format)

        model.set_env(env_selfplay)
        model.learn(
            total_timesteps=steps_per_gen,
            reset_num_timesteps=False,
            tb_log_name=f"PPO_SelfPlay_Gen{gen}",
            callback=make_callbacks(frozen_opp, f"ppo_sp_gen{gen}"),
        )

        current_model_path = f"models/ppo_selfplay_gen{gen}"
        model.save(current_model_path)
        env_selfplay.close()

        prev_model_path = current_model_path

    # ------------------------------------------------------------------------
    # FASE 3: Pulido final contra Greedy (600,000 pasos)
    # ------------------------------------------------------------------------
    print("\nFASE 3: Pulido final contra Greedy (600k steps)")
    greedy_opp_final = MaxDamagePlayer(battle_format=battle_format, log_level=40)
    env_greedy_final = make_gym_env(opponent=greedy_opp_final, battle_format=battle_format)

    model.set_env(env_greedy_final)
    model.learn(
        total_timesteps=600_000,
        reset_num_timesteps=False,
        tb_log_name="PPO_3_Polish_Greedy",
        callback=make_callbacks(greedy_opp_final, "ppo_p3_polish"),
    )
    env_greedy_final.close()

    model.save("models/ppo_final_champion")
    print("\nEntrenamiento completado. Total: 9,000,000 pasos.")
    print("Modelo guardado en 'models/ppo_final_champion.zip'")


if __name__ == "__main__":
    main()