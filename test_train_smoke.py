import os
import shutil
from typing import Callable
from poke_env.player import RandomPlayer
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CallbackList, CheckpointCallback
from agents.greedy_player import MaxDamagePlayer
from agents.rl_player import FrozenRLPlayer
from env.pokemon_env import make_gym_env

# Implementaciones de train.py para un test de humo rápido para comprobar que el pipeline funciona bn.
def linear_schedule(initial_value: float, final_value: float = 2.5e-5) -> Callable[[float], float]:
    def func(progress_remaining: float) -> float:
        return final_value + progress_remaining * (initial_value - final_value)
    return func

class CleanBattlesCallback(BaseCallback):

    def __init__(self, opponent, clean_freq: int = 512, verbose: int = 0):
        super().__init__(verbose)
        self.opponent = opponent
        self.clean_freq = clean_freq

    @staticmethod
    def _purge_finished(player_or_env) -> int:
        purged = 0
        for attr in ("_battles", "battles"):
            battles_dict = getattr(player_or_env, attr, None)
            if isinstance(battles_dict, dict):
                finished_tags = [
                    tag for tag, b in battles_dict.items()
                    if getattr(b, "finished", False)
                ]
                for tag in finished_tags:
                    del battles_dict[tag]
                purged += len(finished_tags)
        return purged

    def _on_step(self) -> bool:
        if self.n_calls % self.clean_freq == 0:
            try:
                n_opp = self._purge_finished(self.opponent)
                raw_env = self.training_env.envs[0].unwrapped.env  # type: ignore[attr-defined]
                n_env = self._purge_finished(raw_env)
                if hasattr(raw_env, "agent1"):
                    n_env += self._purge_finished(raw_env.agent1)
                print(f"  [Limpieza RAM OK] Batallas purgadas -> Oponente: {n_opp}, Entorno: {n_env}")
            except Exception as e:
                print(f"  [Error en limpieza de memoria]: {e}")
        return True


def make_smoke_callbacks(opponent, phase_prefix: str) -> CallbackList:
    checkpoint = CheckpointCallback(
        save_freq=1024,
        save_path="./models_smoke/checkpoints/",
        name_prefix=phase_prefix,
    )
    cleaner = CleanBattlesCallback(opponent=opponent, clean_freq=512)
    return CallbackList([checkpoint, cleaner])


def main():
    os.makedirs("models_smoke", exist_ok=True)
    os.makedirs("models_smoke/checkpoints", exist_ok=True)
    os.makedirs("logs_smoke", exist_ok=True)

    battle_format = "gen9randombattle"
    steps_per_phase = 2048  # 1 rollout completo por fase (~15-20s cada una)

    try:
        # --------------------------------------------------------------------
        # FASE 1A: Fundamentos contra RandomPlayer
        # --------------------------------------------------------------------
        print("\n[1/4] Probando Fase 1A: PPO vs RandomPlayer...")
        random_opp = RandomPlayer(battle_format=battle_format, log_level=40)
        env_random = make_gym_env(opponent=random_opp, battle_format=battle_format)

        model = PPO(
            policy="MlpPolicy",
            env=env_random,
            learning_rate=linear_schedule(2.5e-4, 2.5e-5),
            n_steps=1024,
            batch_size=128,
            n_epochs=5,
            gamma=0.99,
            ent_coef=0.015,
            policy_kwargs=dict(net_arch=[256, 256]),
            verbose=0,
            tensorboard_log="./logs_smoke/",
            device="cpu",
        )

        model.learn(
            total_timesteps=steps_per_phase,
            tb_log_name="SMOKE_1_vs_Random",
            callback=make_smoke_callbacks(random_opp, "smoke_p1_random"),
        )
        model.save("models_smoke/ppo_phase1_random")
        env_random.close()

        # --------------------------------------------------------------------
        # FASE 1B: Aprender contra agente Greedy
        # --------------------------------------------------------------------
        print("[2/4] Probando Fase 1B: PPO vs MaxDamagePlayer...")
        greedy_opp = MaxDamagePlayer(battle_format=battle_format, log_level=40)
        env_greedy = make_gym_env(opponent=greedy_opp, battle_format=battle_format)

        model.ent_coef = 0.008
        model.set_env(env_greedy)
        model.learn(
            total_timesteps=steps_per_phase,
            reset_num_timesteps=False,
            tb_log_name="SMOKE_2_vs_Greedy",
            callback=make_smoke_callbacks(greedy_opp, "smoke_p1_greedy"),
        )
        model.save("models_smoke/ppo_phase1_greedy")
        env_greedy.close()

        # --------------------------------------------------------------------
        # FASE 2: Self-Play Iterativo (2 Generaciones para validar bucle)
        # --------------------------------------------------------------------
        n_generations = 2
        prev_model_path = "models_smoke/ppo_phase1_greedy"
        model.ent_coef = 0.004

        for gen in range(1, n_generations + 1):
            print(f"[3/4] Probando Fase 2 (Self-Play Gen {gen}/{n_generations}) vs {prev_model_path}...")
            frozen_opp = FrozenRLPlayer(
                model_path=prev_model_path,
                battle_format=battle_format,
                log_level=40,
            )
            env_selfplay = make_gym_env(opponent=frozen_opp, battle_format=battle_format)

            model.set_env(env_selfplay)
            model.learn(
                total_timesteps=steps_per_phase,
                reset_num_timesteps=False,
                tb_log_name=f"SMOKE_SelfPlay_Gen{gen}",
                callback=make_smoke_callbacks(frozen_opp, f"smoke_sp_gen{gen}"),
            )

            current_model_path = f"models_smoke/ppo_selfplay_gen{gen}"
            model.save(current_model_path)
            env_selfplay.close()

            prev_model_path = current_model_path

        # --------------------------------------------------------------------
        # FASE 3: Pulido final contra Greedy
        # --------------------------------------------------------------------
        print("[4/4] Probando Fase 3: Pulido final vs Greedy...")
        greedy_opp_final = MaxDamagePlayer(battle_format=battle_format, log_level=40)
        env_greedy_final = make_gym_env(opponent=greedy_opp_final, battle_format=battle_format)

        model.set_env(env_greedy_final)
        model.learn(
            total_timesteps=steps_per_phase,
            reset_num_timesteps=False,
            tb_log_name="SMOKE_3_Polish_Greedy",
            callback=make_smoke_callbacks(greedy_opp_final, "smoke_p3_polish"),
        )
        env_greedy_final.close()

        model.save("models_smoke/ppo_final_champion")
        print("\nTodo el pipeline es 100% estable.")

    finally:
        # Limpia carpetas temporales incluso si ocurre algún error
        shutil.rmtree("models_smoke", ignore_errors=True)
        shutil.rmtree("logs_smoke", ignore_errors=True)


if __name__ == "__main__":
    main()