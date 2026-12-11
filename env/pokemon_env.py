from typing import Any
import gymnasium as gym
import numpy as np
from gymnasium.spaces import Box, Space
from poke_env.battle import AbstractBattle, MoveCategory
from poke_env.environment import SinglesEnv, SingleAgentWrapper
from poke_env.player import Player


# Entorno con recompensas anti-greedy

class PokemonRLEnv(SinglesEnv):

    _battle_state_cache: dict[str, dict[str, Any]]

    def __init__(self, **kwargs: Any):
        super().__init__(**kwargs)
        self._battle_state_cache = {}
        low = np.full(28, -1.0, dtype=np.float32)
        high = np.full(28, 4.0, dtype=np.float32)
        obs_spaces: dict[str, Space[Any]] = {
            agent: Box(low=low, high=high, dtype=np.float32)
            for agent in self.possible_agents
        }
        self.observation_spaces = obs_spaces  # type: ignore[assignment]

    def _get_team_metrics(self, battle: AbstractBattle) -> dict[str, Any]:

        # Vida del equipo y debilitados
        my_team_hp = sum(p.current_hp_fraction for p in battle.team.values())
        my_fainted = sum(1 for p in battle.team.values() if p.fainted)

        # Registramos vida conocida de cada rival revelado y sus debilitados
        opp_hp_map = {
            species: p.current_hp_fraction
            for species, p in battle.opponent_team.items()
        }
        opp_fainted = sum(1 for p in battle.opponent_team.values() if p.fainted)

        # estados alterados de todos
        my_status_count = sum(1 for p in battle.team.values() if p.status is not None and not p.fainted)
        opp_status_count = sum(1 for p in battle.opponent_team.values() if p.status is not None and not p.fainted)

        active = battle.active_pokemon
        my_pos_boosts = sum(max(0, v) for v in active.boosts.values()) if active else 0

        return {
            "my_team_hp": my_team_hp,
            "opp_hp_map": opp_hp_map,
            "my_fainted": my_fainted,
            "opp_fainted": opp_fainted,
            "my_status_count": my_status_count,
            "opp_status_count": opp_status_count,
            "my_pos_boosts": my_pos_boosts,
            "terminal_given": False,
        }

    def calc_reward(self, battle: AbstractBattle) -> float:

        battle_id = battle.battle_tag
        current = self._get_team_metrics(battle)

        if battle_id not in self._battle_state_cache:
            self._battle_state_cache[battle_id] = current
            return 0.0

        prev = self._battle_state_cache[battle_id]
        reward = 0.0

        # Recompensa Terminal (entregada una sola vez)
        if battle.finished:
            if not prev["terminal_given"]:
                prev["terminal_given"] = True
                if battle.won:
                    reward += 15.0
                elif battle.lost:
                    reward -= 15.0
            return float(reward)

        # Diferencial Neto de HP (comparando especies ya conocidas para evitar saltos al revelar)
        delta_my_hp = current["my_team_hp"] - prev["my_team_hp"]

        delta_opp_hp = 0.0
        for species, curr_hp in current["opp_hp_map"].items():
            # Si es la primera vez que vemos al Pokémon rival, asumimos que partió en 1.0
            prev_hp = prev["opp_hp_map"].get(species, 1.0)
            delta_opp_hp += (curr_hp - prev_hp)

        reward += (delta_my_hp - delta_opp_hp) * 2.0

        # Conteo de Pokémon Debilitados (KOs: +-1.5)
        new_opp_fainted = current["opp_fainted"] - prev["opp_fainted"]
        new_my_fainted = current["my_fainted"] - prev["my_fainted"]
        reward += (new_opp_fainted * 1.5) - (new_my_fainted * 1.5)

        # Estados Alterados (+-0.25) y Boosts (+0.05 por nivel neto ganado, topeado a +4)
        new_opp_status = max(0, current["opp_status_count"] - prev["opp_status_count"])
        new_my_status = max(0, current["my_status_count"] - prev["my_status_count"])
        reward += (new_opp_status * 0.25) - (new_my_status * 0.25)

        delta_boosts = current["my_pos_boosts"] - prev["my_pos_boosts"]
        if delta_boosts > 0 and current["my_pos_boosts"] <= 4:
            reward += delta_boosts * 0.05

        # Penalización por tiempo (-0.02 por turno)
        reward -= 0.02

        # Actualizamos estado previo conservando el historial de especies rivales
        merged_opp_map = {**prev["opp_hp_map"], **current["opp_hp_map"]}
        current["opp_hp_map"] = merged_opp_map
        self._battle_state_cache[battle_id] = current

        return float(reward)


# Compatibilidad con Gymnasium y SB3
class PokemonObservationWrapper(gym.ObservationWrapper):

    def __init__(self, env: SingleAgentWrapper):
        super().__init__(env)
        self.base_env: PokemonRLEnv = env.env  # type: ignore[assignment]
        self.observation_space = Box(
            low=np.full(28, -1.0, dtype=np.float32),
            high=np.full(28, 4.0, dtype=np.float32),
            dtype=np.float32,
        )

    def observation(self, observation: Any) -> np.ndarray:
        battle: AbstractBattle = self.base_env.battle1  # type: ignore[assignment]

        moves_base_power = np.zeros(4, dtype=np.float32)
        moves_dmg_multiplier = np.ones(4, dtype=np.float32)
        moves_stab = np.zeros(4, dtype=np.float32)

        active = battle.active_pokemon if battle else None
        opponent = battle.opponent_active_pokemon if battle else None

        if battle:
            for i, move in enumerate(battle.available_moves[:4]):
                moves_base_power[i] = move.base_power / 100.0
                if opponent is not None and move.category != MoveCategory.STATUS:
                    moves_dmg_multiplier[i] = opponent.damage_multiplier(move)
                if active is not None and move.type in active.types:
                    moves_stab[i] = 1.0

        my_hp = active.current_hp_fraction if active else 0.0
        opp_hp = opponent.current_hp_fraction if opponent else 0.0

        my_alive = (sum(1 for p in battle.team.values() if not p.fainted) / 6.0) if battle else 1.0
        opp_fainted = sum(1 for p in battle.opponent_team.values() if p.fainted) if battle else 0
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

# Wrappea el entorno de poke-env como un entorno Gymnasium Box(28,) para usar con SB3
def make_gym_env(opponent: Player, battle_format: str = "gen9randombattle") -> gym.Env:
    """
    Crea y envuelve el entorno de poke-env como un entorno Gymnasium Box(28,) listo para SB3.
    """
    raw_env = PokemonRLEnv(battle_format=battle_format, strict=False, log_level=40)
    wrapped = SingleAgentWrapper(raw_env, opponent)
    return PokemonObservationWrapper(wrapped)