import os
from typing import Callable, List
import torch
from poke_env.player import Player, RandomPlayer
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
    os.makedirs("models/checkpoints_v3", exist_ok=True)
    os.makedirs("logs_tensorboard_v3", exist_ok=True)

    battle_format = "gen9randombattle"
    obs_version = "v3"

    random_opp = RandomPlayer(battle_format=battle_format, log_level=40)
    greedy_opp = MaxDamagePlayer(battle_format=battle_format, log_level=40)

    # FASE 1A: Calentamiento contra Random (500k pasos)
    print("FASE 1A: ENTRENAMIENTO CONTRA RANDOM (500k pasos)")
    env_random = make_gym_env(opponent=random_opp, battle_format=battle_format, obs_version=obs_version)
    model = PPO(
        policy="MlpPolicy",
        env=env_random,
        learning_rate=linear_schedule(2.5e-4, 1.5e-4),
        n_steps=2048,
        batch_size=128,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.01,
        policy_kwargs={"net_arch": [256, 256]},
        tensorboard_log="./logs_tensorboard_v3/",
        device="cpu",
        verbose=1,
    )
    model.learn(
        total_timesteps=500_000,
        tb_log_name="V3_1A_vs_Random",
        callback=CleanBattlesCallback([random_opp], clean_freq=20_000),
    )
    env_random.close()

    # FASE 1B: Currículo fuerte contra Greedy (3,000,000 pasos)
    print("\nFASE 1B: ENTRENAMIENTO CONTRA GREEDY (3.0M pasos)")
    model.learning_rate = linear_schedule(1.5e-4, 5e-5)
    model.ent_coef = 0.008
    env_greedy = make_gym_env(opponent=greedy_opp, battle_format=battle_format, obs_version=obs_version)
    model.set_env(env_greedy)
    ckpt_cb = CheckpointCallback(save_freq=500_000, save_path="models/checkpoints_v3", name_prefix="v3_greedy")
    model.learn(
        total_timesteps=3_000_000,
        reset_num_timesteps=False,
        tb_log_name="V3_1B_vs_Greedy",
        callback=CallbackList([CleanBattlesCallback([greedy_opp], clean_freq=20_000), ckpt_cb]),
    )
    env_greedy.close()

    base_v3_path = "models/ppo_v3_pre_selfplay"
    model.save(base_v3_path)
    print(f"Modelo base guardado en '{base_v3_path}.zip'")

    # FASE 2: 6 ciclos de Fictitious Self-Play con ancla Greedy (1M pasos/ciclo = 6.0M pasos)
    model.learning_rate = linear_schedule(8e-5, 2e-5)
    model.ent_coef = 0.005
    pool_paths = [base_v3_path]

    for cycle in range(1, 7):
        print(f"\nCICLO FSP {cycle}/6")

        # 400k pasos ancla contra Greedy
        env_anchor = make_gym_env(opponent=greedy_opp, battle_format=battle_format, obs_version=obs_version)
        model.set_env(env_anchor)
        model.learn(
            total_timesteps=400_000,
            reset_num_timesteps=False,
            tb_log_name=f"V3_FSP_Cycle{cycle}_AnchorGreedy",
            callback=CleanBattlesCallback([greedy_opp], clean_freq=20_000),
        )
        env_anchor.close()

        # 600k pasos repartidos entre todas las versiones previas del pool
        steps_per_opp = 600_000 // len(pool_paths)
        for idx, opp_path in enumerate(pool_paths):
            print(f"  -> Enfrentando a miembro del pool V3 [{idx+1}/{len(pool_paths)}]: {opp_path}")
            rl_opp = FrozenRLPlayer(model_path=opp_path, battle_format=battle_format, log_level=40)
            env_rl = make_gym_env(opponent=rl_opp, battle_format=battle_format, obs_version=obs_version)
            model.set_env(env_rl)
            model.learn(
                total_timesteps=steps_per_opp,
                reset_num_timesteps=False,
                tb_log_name=f"V3_FSP_Cycle{cycle}_Pool_{idx}",
                callback=CleanBattlesCallback([rl_opp], clean_freq=20_000),
            )
            env_rl.close()

        cycle_path = f"models/ppo_v3_fsp_cycle{cycle}"
        model.save(cycle_path)
        pool_paths.append(cycle_path)

    # FASE 3: contra Greedy (500k pasos -> 10.0M totales)
    print("\nFASE 3: VS GREEDY (500k pasos)")
    model.ent_coef = 0.002
    env_final = make_gym_env(opponent=greedy_opp, battle_format=battle_format, obs_version=obs_version)
    model.set_env(env_final)
    model.learn(
        total_timesteps=500_000,
        reset_num_timesteps=False,
        tb_log_name="V3_Final_Polish",
        callback=CleanBattlesCallback([greedy_opp], clean_freq=20_000),
    )
    env_final.close()

    model.save("models/ppo_final_champion_v3")
    print("\nEntrenamiento completado. Guardado en 'models/ppo_final_champion_v3.zip'")


if __name__ == "__main__":
    main()