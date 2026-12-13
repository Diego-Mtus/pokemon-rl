import os
import shutil
from typing import Callable
from poke_env.player import RandomPlayer
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CallbackList, CheckpointCallback
from agents.greedy_player import MaxDamagePlayer
from agents.rl_player import FrozenRLPlayer
from env.pokemon_env import make_gym_env


def linear_schedule(initial_value: float, final_value: float = 2e-5) -> Callable[[float], float]:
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
    obs_version = "v3"
    steps_per_phase = 2048  # 1 rollout completo por sub-fase (10-15s cada una)

    try:
        # --------------------------------------------------------------------
        # FASE 1A: Fundamentos V3 (56 features) contra RandomPlayer
        # --------------------------------------------------------------------
        print("\n[1/4] Probando Fase 1A V3 (56 features): PPO vs RandomPlayer...")
        random_opp = RandomPlayer(battle_format=battle_format, log_level=40)
        env_random = make_gym_env(
            opponent=random_opp,
            battle_format=battle_format,
            obs_version=obs_version,
        )
        assert env_random.observation_space.shape == (56,), f"Shape inesperado: {env_random.observation_space.shape}"

        model = PPO(
            policy="MlpPolicy",
            env=env_random,
            learning_rate=linear_schedule(2.5e-4, 1.5e-4),
            n_steps=1024,
            batch_size=128,
            n_epochs=5,
            gamma=0.99,
            ent_coef=0.01,
            policy_kwargs={"net_arch": [256, 256]},
            verbose=0,
            tensorboard_log="./logs_smoke/",
            device="cpu",
        )

        model.learn(
            total_timesteps=steps_per_phase,
            tb_log_name="SMOKE_V3_1A_vs_Random",
            callback=make_smoke_callbacks(random_opp, "smoke_v3_random"),
        )
        env_random.close()

        # --------------------------------------------------------------------
        # FASE 1B: Currículo contra Greedy
        # --------------------------------------------------------------------
        print("[2/4] Probando Fase 1B V3: PPO vs MaxDamagePlayer...")
        greedy_opp = MaxDamagePlayer(battle_format=battle_format, log_level=40)
        env_greedy = make_gym_env(
            opponent=greedy_opp,
            battle_format=battle_format,
            obs_version=obs_version,
        )

        model.ent_coef = 0.008
        model.set_env(env_greedy)
        model.learn(
            total_timesteps=steps_per_phase,
            reset_num_timesteps=False,
            tb_log_name="SMOKE_V3_1B_vs_Greedy",
            callback=make_smoke_callbacks(greedy_opp, "smoke_v3_greedy"),
        )
        base_v3_path = "models_smoke/ppo_v3_pre_selfplay"
        model.save(base_v3_path)
        env_greedy.close()

        # --------------------------------------------------------------------
        # FASE 2: Fictitious Self-Play (2 Ciclos con Ancla Greedy + Pool RL)
        # --------------------------------------------------------------------
        n_cycles = 2
        pool_paths = [base_v3_path]
        model.ent_coef = 0.005

        for cycle in range(1, n_cycles + 1):
            print(f"[3/4] Probando Ciclo FSP {cycle}/{n_cycles} (Ancla Greedy + Pool de {len(pool_paths)} modelos)...")

            # Tramo Ancla contra Greedy
            env_anchor = make_gym_env(
                opponent=greedy_opp,
                battle_format=battle_format,
                obs_version=obs_version,
            )
            model.set_env(env_anchor)
            model.learn(
                total_timesteps=steps_per_phase,
                reset_num_timesteps=False,
                tb_log_name=f"SMOKE_V3_FSP_Cycle{cycle}_AnchorGreedy",
                callback=make_smoke_callbacks(greedy_opp, f"smoke_v3_c{cycle}_anchor"),
            )
            env_anchor.close()

            # Tramo Pool acumulado (valida autodetección de 56 features en FrozenRLPlayer)
            steps_per_opp = steps_per_phase // len(pool_paths)
            for idx, opp_path in enumerate(pool_paths):
                frozen_opp = FrozenRLPlayer(
                    model_path=opp_path,
                    battle_format=battle_format,
                    log_level=40,
                )
                assert frozen_opp.obs_version == "v3", f"Obs version incorrecta: {frozen_opp.obs_version}"
                env_rl = make_gym_env(
                    opponent=frozen_opp,
                    battle_format=battle_format,
                    obs_version=obs_version,
                )
                model.set_env(env_rl)
                model.learn(
                    total_timesteps=steps_per_opp,
                    reset_num_timesteps=False,
                    tb_log_name=f"SMOKE_V3_FSP_Cycle{cycle}_Pool_{idx}",
                    callback=make_smoke_callbacks(frozen_opp, f"smoke_v3_c{cycle}_pool{idx}"),
                )
                env_rl.close()

            cycle_path = f"models_smoke/ppo_v3_fsp_cycle{cycle}"
            model.save(cycle_path)
            pool_paths.append(cycle_path)

        # --------------------------------------------------------------------
        # FASE 3: Pulido final contra Greedy + prueba retrocompatibilidad v2 (28 features)
        # --------------------------------------------------------------------
        print("[4/4] Probando Fase 3: Pulido final V3 + verificación de retrocompatibilidad v2...")
        model.ent_coef = 0.002
        env_final = make_gym_env(
            opponent=greedy_opp,
            battle_format=battle_format,
            obs_version=obs_version,
        )
        model.set_env(env_final)
        model.learn(
            total_timesteps=steps_per_phase,
            reset_num_timesteps=False,
            tb_log_name="SMOKE_V3_Final_Polish",
            callback=make_smoke_callbacks(greedy_opp, "smoke_v3_polish"),
        )
        env_final.close()
        model.save("models_smoke/ppo_final_champion_v3")

        # Verifica que FrozenRLPlayer sigue cargando v2 (28 features) si existe
        if os.path.exists("models/ppo_final_champion_v2.zip"):
            v2_agent = FrozenRLPlayer(
                model_path="models/ppo_final_champion_v2",
                battle_format=battle_format,
                log_level=40,
            )
            assert v2_agent.obs_version == "v1", f"Se esperaba 'v1' para v2, obtuvo: {v2_agent.obs_version}"
            print("  [Compatibilidad OK] FrozenRLPlayer detectó 28 features en v2 y 56 features en v3.")

        print("\nTodo el pipeline es 100% estable.")

    finally:
        shutil.rmtree("models_smoke", ignore_errors=True)
        shutil.rmtree("logs_smoke", ignore_errors=True)


if __name__ == "__main__":
    main()