import asyncio
import itertools
import os
import time
import matplotlib.pyplot as plt
from matplotlib.container import BarContainer
import numpy as np
import pandas as pd
import seaborn as sns
from poke_env.player import Player, RandomPlayer
from agents.greedy_player import MaxDamagePlayer
from agents.rl_player import FrozenRLPlayer


# Para instanciar copias de los agentes según su nombre
def build_agent(agent_name: str, battle_format: str) -> Player:
    if agent_name == "Random":
        return RandomPlayer(battle_format=battle_format, log_level=40)
    if agent_name == "Greedy":
        return MaxDamagePlayer(battle_format=battle_format, log_level=40)
    if agent_name == "PPO_PreSelfPlay":
        return FrozenRLPlayer(
            model_path="models/ppo_phase1_greedy",
            battle_format=battle_format,
            log_level=40,
        )
    if agent_name == "PPO_Champion":
        return FrozenRLPlayer(
            model_path="models/ppo_final_champion",
            battle_format=battle_format,
            log_level=40,
        )
    if agent_name == "PPO_Champion_v2":
        return FrozenRLPlayer(
            model_path="models/ppo_final_champion_v2",
            battle_format=battle_format,
            log_level=40,
        )
    if agent_name == "PPO_Champion_v3":
        return FrozenRLPlayer(
            model_path="models/ppo_final_champion_v3",
            battle_format=battle_format,
            log_level=40,
        )
    raise ValueError(f"Agente desconocido: {agent_name}")


# Ejecuta n batallas entre dos agentes y extrae Win Rate y turnos promedio.
async def run_matchup(
    name_a: str,
    name_b: str,
    n_battles: int,
    battle_format: str,
) -> dict:
    player_a = build_agent(name_a, battle_format)
    player_b = build_agent(name_b, battle_format)

    t0 = time.time()
    await player_a.battle_against(player_b, n_battles=n_battles)
    elapsed = time.time() - t0

    finished = player_a.n_finished_battles
    wins_a = player_a.n_won_battles
    wins_b = player_b.n_won_battles
    ties = finished - wins_a - wins_b

    winrate_a = (wins_a / finished) * 100.0 if finished > 0 else 0.0
    winrate_b = (wins_b / finished) * 100.0 if finished > 0 else 0.0

    # Extraemos duración promedio en turnos de las batallas terminadas
    turns_list = [b.turn for b in player_a.battles.values() if b.finished]
    avg_turns = float(np.mean(turns_list)) if turns_list else 0.0
    std_turns = float(np.std(turns_list)) if turns_list else 0.0

    # Liberamos memoria de las batallas terminadas antes del siguiente cruce
    for p in (player_a, player_b):
        for attr in ("_battles", "battles"):
            b_dict = getattr(p, attr, None)
            if isinstance(b_dict, dict):
                b_dict.clear()

    print(
        f"  {name_a:<16} vs {name_b:<16} | "
        f"{wins_a:>4}-{wins_b:<4} (Empates: {ties}) | "
        f"WR {name_a}: {winrate_a:5.1f}% | "
        f"Turnos: {avg_turns:4.1f} +- {std_turns:4.1f} | {elapsed:5.1f}s"
    )

    return {
        "agent_a": name_a,
        "agent_b": name_b,
        "battles": finished,
        "wins_a": wins_a,
        "wins_b": wins_b,
        "ties": ties,
        "winrate_a": winrate_a,
        "winrate_b": winrate_b,
        "avg_turns": avg_turns,
        "std_turns": std_turns,
    }


# Genera gráficos comparativos de Win Rate y duración promedio de batallas entre agentes.
def generate_plots(df: pd.DataFrame, agent_names: list[str], output_dir: str) -> None:
    sns.set_theme(style="whitegrid", font_scale=1.05)

    # 1. Matriz Win Rate (Heatmap)
    matrix = pd.DataFrame(np.nan, index=agent_names, columns=agent_names)
    for _, row in df.iterrows():
        a, b = row["agent_a"], row["agent_b"]
        matrix.loc[a, b] = row["winrate_a"]
        matrix.loc[b, a] = row["winrate_b"]

    plt.figure(figsize=(10, 7.5))
    sns.heatmap(
        matrix.astype(float),
        annot=True,
        fmt=".1f",
        cmap="YlGnBu",
        vmin=0,
        vmax=100,
        cbar_kws={"label": "Win Rate (%)"},
        linewidths=1,
    )
    plt.title("Win Rate (%)", pad=14, fontweight="bold")
    plt.xlabel("Oponente")
    plt.ylabel("Agente Evaluado")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "1_winrate_heatmap.png"), dpi=300)
    plt.close()

    # 2. Win Rate Global Promedio por Agente
    overall_stats = []
    for agent in agent_names:
        sub_a = df[df["agent_a"] == agent]
        sub_b = df[df["agent_b"] == agent]
        total_wins = sub_a["wins_a"].sum() + sub_b["wins_b"].sum()
        total_games = sub_a["battles"].sum() + sub_b["battles"].sum()
        overall_wr = (total_wins / total_games) * 100.0 if total_games > 0 else 0.0
        overall_stats.append({"Agente": agent, "WinRateGlobal": overall_wr, "Victorias": total_wins})

    df_overall = pd.DataFrame(overall_stats)

    plt.figure(figsize=(10.5, 5))
    colors = ["#95a5a6", "#e67e22", "#3498db", "#9b59b6", "#2ecc71", "#1abc9c"]
    ax = sns.barplot(
        data=df_overall,
        x="Agente",
        y="WinRateGlobal",
        palette=colors[: len(agent_names)],
        hue="Agente",
        legend=False,
    )
    plt.ylim(0, 108)
    plt.ylabel("Win Rate Global (%)")
    plt.xlabel("")
    plt.title("Desempeño Global en Torneo (2,000 partidas/cruce)", pad=12, fontweight="bold")

    for container in ax.containers:
        if isinstance(container, BarContainer):
            ax.bar_label(container, fmt="%.1f%%", padding=4, fontweight="bold")

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "2_overall_winrate.png"), dpi=300)
    plt.close()

    # 3. Duración Promedio por Cruce (Turnos)
    df["Matchup"] = df["agent_a"] + "\nvs\n" + df["agent_b"]
    plt.figure(figsize=(18, 5.5))
    ax2 = sns.barplot(data=df, x="Matchup", y="avg_turns", color="#5dade2")
    plt.ylim(0, df["avg_turns"].max() * 1.18)
    plt.ylabel("Turnos Promedio por Combate")
    plt.xlabel("")
    plt.xticks(fontsize=8.5)
    plt.title("Duración Promedio de Batalla por Enfrentamiento", pad=12, fontweight="bold")

    for container in ax2.containers:
        if isinstance(container, BarContainer):
            ax2.bar_label(container, fmt="%.1f", padding=4, fontweight="bold")

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "3_avg_turns_comparison.png"), dpi=300)
    plt.close()


async def main():
    os.makedirs("results", exist_ok=True)
    battle_format = "gen9randombattle"
    battles_per_matchup = 2000  # 15 cruces x 2000 = 30,000 partidas totales

    agents = [
        "Random",
        "Greedy",
        "PPO_PreSelfPlay",
        "PPO_Champion",
        "PPO_Champion_v2",
        "PPO_Champion_v3",
    ]
    matchups = list(itertools.combinations(agents, 2))
    total_games = len(matchups) * battles_per_matchup

    print(f"INICIANDO TORNEO ({total_games} partidas totales)\n")
    start_all = time.time()

    records = []
    for agent_a, agent_b in matchups:
        res = await run_matchup(agent_a, agent_b, battles_per_matchup, battle_format)
        records.append(res)

    df_results = pd.DataFrame(records)
    csv_path = "results/tournament_metrics.csv"
    df_results.to_csv(csv_path, index=False)

    generate_plots(df_results, agents, "results")

    print(f"\nTORNEO FINALIZADO EN {time.time() - start_all:.1f}s")
    print(f"Métricas guardadas en: {csv_path}")
    print("Gráficos generados en la carpeta 'results/':")
    print("  - 1_winrate_heatmap.png")
    print("  - 2_overall_winrate.png")
    print("  - 3_avg_turns_comparison.png")


if __name__ == "__main__":
    asyncio.run(main())