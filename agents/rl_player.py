from typing import Any, cast
import numpy as np
from poke_env.battle import AbstractBattle, Battle
from poke_env.environment.singles_env import SinglesEnv
from poke_env.player import Player
from stable_baselines3 import PPO
from env.pokemon_env import embed_battle


# Se movió campo de observación a env/pokemon_env.py con las modificaciones para alternar entre versiones
class FrozenRLPlayer(Player):

    def __init__(self, model_path: str, **kwargs: Any):
        super().__init__(**kwargs)
        self.model = PPO.load(model_path, device="cpu")
        obs_shape = self.model.observation_space.shape
        obs_dim = obs_shape[0] if obs_shape else 28
        self.obs_version = "v1" if obs_dim == 28 else "v3"

    def choose_move(self, battle: AbstractBattle):
        obs = embed_battle(battle, obs_version=self.obs_version)
        action, _ = self.model.predict(obs, deterministic=True)
        return SinglesEnv.action_to_order(
            np.int64(int(action)),
            cast(Battle, battle),
            fake=False,
            strict=False,
        )