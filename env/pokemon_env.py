from typing import Any
import gymnasium as gym
import numpy as np
from gymnasium.spaces import Box, Space
from poke_env.battle import AbstractBattle, MoveCategory, SideCondition, Status
from poke_env.environment import SinglesEnv, SingleAgentWrapper
from poke_env.player import Player


# Para cambiar entre campos de observación
def embed_battle(battle: AbstractBattle | None, obs_version: str = "v3") -> np.ndarray:

    dim = 28 if obs_version == "v1" else 56
    if battle is None:
        return np.zeros(dim, dtype=np.float32)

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

    base_vec = np.concatenate([
        moves_base_power,
        moves_dmg_multiplier,
        moves_stab,
        np.array([my_hp, opp_hp, my_alive, opp_alive], dtype=np.float32),
        np.array(my_boosts, dtype=np.float32),
        np.array(opp_boosts, dtype=np.float32),
        np.array([my_status, opp_status], dtype=np.float32),
    ]).astype(np.float32)

    if obs_version == "v1":
        return base_vec

    #  MEJORA DE NUEVA VERSIÓN
    # Categoría y prioridad de los 4 movimientos disponibles (8 features)
    moves_category = np.zeros(4, dtype=np.float32)
    moves_priority = np.zeros(4, dtype=np.float32)
    for i, move in enumerate(battle.available_moves[:4]):
        if move.category == MoveCategory.PHYSICAL:
            moves_category[i] = 0.33
        elif move.category == MoveCategory.SPECIAL:
            moves_category[i] = 0.66
        else:
            moves_category[i] = 1.0

        try:
            prio = move.priority
        except KeyError:
            prio = move.entry.get("priority", 0) if getattr(move, "entry", None) else 0
        moves_priority[i] = np.clip(prio / 5.0, -1.0, 1.0)

    # Tipo específico de estado alterado: [BRN/PSN/TOX, PAR, SLP/FRZ] (6 features)
    def encode_status(mon) -> list[float]:
        if mon is None or mon.status is None:
            return [0.0, 0.0, 0.0]
        s = mon.status
        dot = 1.0 if s in (Status.BRN, Status.PSN, Status.TOX) else 0.0
        par = 1.0 if s == Status.PAR else 0.0
        incap = 1.0 if s in (Status.SLP, Status.FRZ) else 0.0
        return [dot, par, incap]

    status_detail = np.array(encode_status(active) + encode_status(opponent), dtype=np.float32)

    # Velocidad relativa efectiva + amenaza de STAB rival (2 features)
    def effective_spe(mon) -> float:
        if mon is None:
            return 100.0
        base_spe = float(mon.base_stats.get("spe", 100))
        boost = mon.boosts.get("spe", 0)
        mult = (2.0 + boost) / 2.0 if boost >= 0 else 2.0 / (2.0 - boost)
        if mon.status == Status.PAR:
            mult *= 0.5
        return max(1.0, base_spe * mult)

    my_spe = effective_spe(active)
    opp_spe = effective_spe(opponent)
    speed_ratio = my_spe / (my_spe + opp_spe)

    opp_threat = 1.0
    if active is not None and opponent is not None:
        opp_types = [t for t in opponent.types if t is not None]
        if opp_types:
            opp_threat = max(active.damage_multiplier(t) for t in opp_types)

    tactical_scalars = np.array([speed_ratio, min(opp_threat, 4.0)], dtype=np.float32)

    # Entry Hazards en ambos campos (4 features)
    my_sc = battle.side_conditions
    opp_sc = battle.opponent_side_conditions
    hazards = np.array([
        1.0 if SideCondition.STEALTH_ROCK in my_sc else 0.0,
        my_sc.get(SideCondition.SPIKES, 0) / 3.0,
        1.0 if SideCondition.STEALTH_ROCK in opp_sc else 0.0,
        opp_sc.get(SideCondition.SPIKES, 0) / 3.0,
    ], dtype=np.float32)

    # Banca disponible: HP y resistencia defensiva de hasta 4 cambios disponibles (8 features)
    switch_hps = np.zeros(4, dtype=np.float32)
    switch_def_mults = np.full(4, 2.0, dtype=np.float32)
    opp_types = [t for t in opponent.types if t is not None] if opponent is not None else []

    for i, sw in enumerate(battle.available_switches[:4]):
        switch_hps[i] = sw.current_hp_fraction
        if opp_types:
            switch_def_mults[i] = max(sw.damage_multiplier(t) for t in opp_types)
        else:
            switch_def_mults[i] = 1.0

    return np.concatenate([
        base_vec,
        moves_category,
        moves_priority,
        status_detail,
        tactical_scalars,
        hazards,
        switch_hps,
        switch_def_mults,
    ]).astype(np.float32)


class PokemonRLEnv(SinglesEnv):

    _battle_state_cache: dict[str, dict[str, Any]]

    def __init__(self, obs_version: str = "v3", **kwargs: Any):
        super().__init__(**kwargs)
        self.obs_version = obs_version
        self._battle_state_cache = {}
        dim = 28 if obs_version == "v1" else 56
        low = np.full(dim, -1.0, dtype=np.float32)
        high = np.full(dim, 4.0, dtype=np.float32)
        obs_spaces: dict[str, Space[Any]] = {
            agent: Box(low=low, high=high, dtype=np.float32)
            for agent in self.possible_agents
        }
        self.observation_spaces = obs_spaces  # type: ignore[assignment]

    def _get_team_metrics(self, battle: AbstractBattle) -> dict[str, Any]:
        my_team_hp = sum(p.current_hp_fraction for p in battle.team.values())
        my_fainted = sum(1 for p in battle.team.values() if p.fainted)

        opp_hp_map = {
            species: p.current_hp_fraction
            for species, p in battle.opponent_team.items()
        }
        opp_fainted = sum(1 for p in battle.opponent_team.values() if p.fainted)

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

        if battle.finished:
            if not prev["terminal_given"]:
                prev["terminal_given"] = True
                if battle.won:
                    reward += 15.0
                elif battle.lost:
                    reward -= 15.0
            return float(reward)

        delta_my_hp = current["my_team_hp"] - prev["my_team_hp"]
        delta_opp_hp = 0.0
        for species, curr_hp in current["opp_hp_map"].items():
            prev_hp = prev["opp_hp_map"].get(species, 1.0)
            delta_opp_hp += (curr_hp - prev_hp)

        reward += (delta_my_hp - delta_opp_hp) * 2.0

        new_opp_fainted = current["opp_fainted"] - prev["opp_fainted"]
        new_my_fainted = current["my_fainted"] - prev["my_fainted"]
        reward += (new_opp_fainted * 1.5) - (new_my_fainted * 1.5)

        new_opp_status = max(0, current["opp_status_count"] - prev["opp_status_count"])
        new_my_status = max(0, current["my_status_count"] - prev["my_status_count"])
        reward += (new_opp_status * 0.25) - (new_my_status * 0.25)

        delta_boosts = current["my_pos_boosts"] - prev["my_pos_boosts"]
        if delta_boosts > 0 and current["my_pos_boosts"] <= 4:
            reward += delta_boosts * 0.05

        reward -= 0.02

        merged_opp_map = {**prev["opp_hp_map"], **current["opp_hp_map"]}
        current["opp_hp_map"] = merged_opp_map
        self._battle_state_cache[battle_id] = current

        return float(reward)


class PokemonObservationWrapper(gym.ObservationWrapper):

    def __init__(self, env: SingleAgentWrapper, obs_version: str = "v3"):
        super().__init__(env)
        self.base_env: PokemonRLEnv = env.env  # type: ignore[assignment]
        self.obs_version = obs_version
        dim = 28 if obs_version == "v1" else 56
        self.observation_space = Box(
            low=np.full(dim, -1.0, dtype=np.float32),
            high=np.full(dim, 4.0, dtype=np.float32),
            dtype=np.float32,
        )

    def observation(self, observation: Any) -> np.ndarray:
        battle: AbstractBattle = self.base_env.battle1  # type: ignore[assignment]
        return embed_battle(battle, obs_version=self.obs_version)


def make_gym_env(
    opponent: Player,
    battle_format: str = "gen9randombattle",
    obs_version: str = "v3",
) -> gym.Env:
    raw_env = PokemonRLEnv(
        battle_format=battle_format,
        strict=False,
        log_level=40,
        obs_version=obs_version,
    )
    wrapped = SingleAgentWrapper(raw_env, opponent)
    return PokemonObservationWrapper(wrapped, obs_version=obs_version)