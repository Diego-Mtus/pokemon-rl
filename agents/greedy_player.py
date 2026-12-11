# La idea del greedy player es que se base en una heurística simple de corto plazo:
# Si tiene movimientos disponibles, calcula su daño esperado mediante:
#    Potencia base del mov
#    "same-type attack bonus" (STAB) x1.5 si el ataque coincide con el del Pokémon
#    Efectividad del tipo de ataque (x2, x0.5, x0, etc.)
#    Precisión, multiplicando por la probabilidad de acertar el ataque
# Con esto se elige el con mayor puntuación.

# Si no tiene mov ofensivos útiles o está obligado a cambiar (por debilitamiento o cosas así), elige un cambio valido al azar.

import random
from poke_env.player import Player


class MaxDamagePlayer(Player):

    def choose_move(self, battle):
        # Si tenemos movimientos disponibles para atacar
        if battle.available_moves:
            best_move = None
            best_score = -1.0

            active_pokemon = battle.active_pokemon
            opponent_pokemon = battle.opponent_active_pokemon

            for move in battle.available_moves:
                # Potencia base del movimiento (si es 0, no sirve para atacar)
                score = float(move.base_power)

                if score > 0:
                    # Multiplicador de efectividad de tipos contra el rival
                    if opponent_pokemon is not None:
                        type_multiplier = opponent_pokemon.damage_multiplier(move)
                        score *= type_multiplier

                    # Bono STAB
                    if active_pokemon is not None and move.type in active_pokemon.types:
                        score *= 1.5

                    # Ponderar por precisión
                    if isinstance(move.accuracy, (int, float)):
                        score *= move.accuracy

                if score > best_score:
                    best_score = score
                    best_move = move

            # Si encontramos un movimiento ofensivo con daño > 0, lo ejecutamos
            if best_move is not None and best_score > 0:
                return self.create_order(best_move)

        # Si no hay ataques con daño (ej. solo movimientos de estado) o hay que cambiar
        if battle.available_switches:
            return self.create_order(random.choice(battle.available_switches))

        # Fallback por defecto si no aplica ninguna de las anteriores
        return self.choose_random_move(battle)