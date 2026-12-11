import numpy as np
from poke_env.player import RandomPlayer
from env.pokemon_env import make_gym_env


def main():
    opponent = RandomPlayer(battle_format="gen9randombattle", log_level=40)
    env = make_gym_env(opponent=opponent, battle_format="gen9randombattle")

    obs, info = env.reset()
    obs_arr = np.asarray(obs)
    print(f"Shape de observación inicial: {obs_arr.shape}")
    print(f"Espacio de acciones: {env.action_space}")

    total_reward = 0.0
    turns = 0
    done = False
    while not done:
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += float(reward)
        turns += 1
        done = terminated or truncated

    print(f"¡Episodio completado en {turns} turnos! Recompensa total acumulada: {total_reward:.2f}")
    env.close()


if __name__ == "__main__":
    main()