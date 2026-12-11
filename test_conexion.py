import asyncio
import time
from poke_env.player import RandomPlayer

async def main():
    start = time.time()

    # Creamos dos agentes aleatorios conectados al servidor local (puerto 8000 por defecto)
    player_1 = RandomPlayer(battle_format="gen9randombattle")
    player_2 = RandomPlayer(battle_format="gen9randombattle")

    # Ejecutamos 10 batallas de prueba
    await player_1.battle_against(player_2, n_battles=10)

    print(f"¡Conexión exitosa! 10 batallas completadas en {time.time() - start:.2f} segundos.")
    print(f"Victorias Player 1: {player_1.n_won_battles} / {player_1.n_finished_battles}")

if __name__ == "__main__":
    asyncio.run(main())