import os
from typing import Callable
import torch
from poke_env.player import RandomPlayer
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CallbackList, CheckpointCallback
from agents.greedy_player import MaxDamagePlayer
from agents.rl_player import FrozenRLPlayer
from env.pokemon_env import make_gym_env

torch.set_num_threads(2)


def linear_schedule(initial_value: float, final_value: float = 2.5e-5) -> Callable[[float], float]:
    def func(progress_remaining: float) -> float:
        return final_value + progress_remaining * (initial_value - final_value)
    return func


class CleanBattlesCallback(BaseCallback):
    """Libera periódicamente solo las batallas ya terminadas para no tocar la partida en curso."""

    def __init__(self, opponent, clean_freq: int = 20_000, verbose: int = 0):
        super().__init__(verbose)
        self.opponent = opponent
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
    resume_checkpoint = "models/checkpoints/ppo_sp_gen2_3553712_steps.zip"

    # ------------------------------------------------------------------------
    # COMPLETAR FASE 2 - GENERACIÓN 2 (restan ~47,000 pasos vs ppo_selfplay_gen1)
    # ------------------------------------------------------------------------
    print(f"\nREANUDANDO FASE 2 (Resto de Self-Play Gen 2/8) desde {resume_checkpoint}")
    frozen_opp_gen2 = FrozenRLPlayer(
        model_path="models/ppo_selfplay_gen1",
        battle_format=battle_format,
        log_level=40,
    )
    env_gen2 = make_gym_env(opponent=frozen_opp_gen2, battle_format=battle_format)

    model = PPO.load(
        resume_checkpoint,
        env=env_gen2,
        device="cpu",
        custom_objects={"learning_rate": linear_schedule(2.5e-4, 2.5e-5)},
    )
    model.ent_coef = 0.004

    model.learn(
        total_timesteps=50_000,
        reset_num_timesteps=False,
        tb_log_name="PPO_SelfPlay_Gen2",
        callback=make_callbacks(frozen_opp_gen2, "ppo_sp_gen2_resumed"),
    )
    model.save("models/ppo_selfplay_gen2")
    env_gen2.close()

    # ------------------------------------------------------------------------
    # FASE 2: Self-Play Iterativo (Generaciones 3 a 8 x 800k = 4,800,000 pasos)
    # ------------------------------------------------------------------------
    n_generations = 8
    steps_per_gen = 800_000
    prev_model_path = "models/ppo_selfplay_gen2"

    for gen in range(3, n_generations + 1):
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
    print("\nReanudación completada. Total acumulado: ~9,000,000 pasos.")
    print("Modelo campeón guardado en 'models/ppo_final_champion.zip'")


if __name__ == "__main__":
    main()