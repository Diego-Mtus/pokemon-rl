from typing import Any, cast
import numpy as np
from poke_env.battle import AbstractBattle, MoveCategory, Battle
from poke_env.environment.singles_env import SinglesEnv
from poke_env.player import Player
from stable_baselines3 import PPO


# Agente que ejecuta un modelo PPO de Stable-Baselines3 congelado (sin aprendizaje ni exploración).
# Se utiliza como oponente en Self-Play en el proceso de entrenamiento, y para el torneo de evaluación final.

class FrozenRLPlayer(Player):


    def __init__(self, model_path: str, **kwargs: Any):
        super().__init__(**kwargs)
        self.model = PPO.load(model_path, device="cpu")

    # Genera vector de observación igual
    def _embed_battle(self, battle: AbstractBattle) -> np.ndarray:

        moves_base_power = np.zeros(4, dtype=np.float32)
        moves_dmg_multiplier = np.ones(4, dtype=np.float32)
        moves_stab = np.zeros(4, dtype=np.float32)

        active = battle.active_pokemon
        opponent = battle.opponent_active_pokemon

        for i, move in enumerate(battle.available_moves[:4]):
            moves_base_power[i] = move.base_power / 100.0
            if opponent is not None and move.category != MoveCategory.STATUS:
                moves_dmg_multiplier[i] = opponent.damage_multiplier(move)
            if active is not None and move.type in active.types:
                moves_stab[i] = 1.0

        my_hp = active.current_hp_fraction if active else 0.0
        opp_hp = opponent.current_hp_fraction if opponent else 0.0

        my_alive = sum(1 for p in battle.team.values() if not p.fainted) / 6.0
        opp_fainted = sum(1 for p in battle.opponent_team.values() if p.fainted)
        opp_alive = (6 - opp_fainted) / 6.0

        stat_keys = ["atk", "def", "spa", "spd", "spe"]
        my_boosts = [active.boosts.get(s, 0) / 6.0 for s in stat_keys] if active else [0.0] * 5
        opp_boosts = [opponent.boosts.get(s, 0) / 6.0 for s in stat_keys] if opponent else [0.0] * 5

        my_status = 1.0 if (active and active.status is not None) else 0.0
        opp_status = 1.0 if (opponent and opponent.status is not None) else 0.0

        return np.concatenate([
            moves_base_power,
            moves_dmg_multiplier,
            moves_stab,
            np.array([my_hp, opp_hp, my_alive, opp_alive], dtype=np.float32),
            np.array(my_boosts, dtype=np.float32),
            np.array(opp_boosts, dtype=np.float32),
            np.array([my_status, opp_status], dtype=np.float32),
        ]).astype(np.float32)

    def choose_move(self, battle: AbstractBattle):
        obs = self._embed_battle(battle)
        action, _ = self.model.predict(obs, deterministic=True)
        return SinglesEnv.action_to_order(
            np.int64(int(action)),
            cast(Battle, battle),
            fake=False,
            strict=False,
        )