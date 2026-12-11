import asyncio
import time
from poke_env.player import RandomPlayer
from agents.greedy_player import MaxDamagePlayer


async def main():
    start = time.time()

    greedy_player = MaxDamagePlayer(battle_format="gen9randombattle")
    random_player = RandomPlayer(battle_format="gen9randombattle")

    n_battles = 100
    await greedy_player.battle_against(random_player, n_battles=n_battles)

    win_rate = (greedy_player.n_won_battles / greedy_player.n_finished_battles) * 100
    elapsed = time.time() - start

    print(f"--- Resultados de ({n_battles} batallas en {elapsed:.2f}s) ---")
    print(f"Victorias Greedy: {greedy_player.n_won_battles} / {greedy_player.n_finished_battles} ({win_rate:.1f}%)")
    print(f"Victorias Random: {random_player.n_won_battles} / {random_player.n_finished_battles}")


if __name__ == "__main__":
    asyncio.run(main())