import glob
import os
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
import pandas as pd
import seaborn as sns
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

# Suavizado para las curvas
def smooth_ema(values: np.ndarray, weight: float = 0.85) -> np.ndarray:
    if len(values) == 0:
        return values
    smoothed = np.zeros_like(values, dtype=np.float64)
    smoothed[0] = values[0]
    for i in range(1, len(values)):
        smoothed[i] = smoothed[i - 1] * weight + (1.0 - weight) * values[i]
    return smoothed

# Funciones para leer y graficar métricas desde TensorBoard
def load_all_tensorboard_scalars(log_dir: str, tag: str) -> pd.DataFrame:
    event_files = sorted(glob.glob(os.path.join(log_dir, "**", "events.out.tfevents.*"), recursive=True))
    if not event_files:
        raise FileNotFoundError(f"No se encontraron archivos de eventos en '{log_dir}'.")

    records = []
    for fpath in event_files:
        run_name = os.path.basename(os.path.dirname(fpath))
        ea = EventAccumulator(fpath, size_guidance={"scalars": 0})
        ea.Reload()

        if tag not in ea.Tags().get("scalars", []):
            continue

        for event in ea.Scalars(tag):
            records.append({
                "run": run_name,
                "step": event.step,
                "value": event.value,
            })

    if not records:
        raise ValueError(f"La métrica '{tag}' no se encontró en los logs de '{log_dir}'.")

    df = pd.DataFrame(records).sort_values("step").drop_duplicates(subset=["step"], keep="last")
    return df.reset_index(drop=True)


# Agrupa los runs de TensorBoard en las 4 fases del entrenamiento.
def classify_phase(run_name: str) -> str:
    name = run_name.lower()
    if "random" in name:
        return "Fase 1A: vs Random"
    if "2_vs_greedy" in name:
        return "Fase 1B: vs Greedy"
    if "selfplay" in name:
        return "Fase 2: Self-Play (8 Gens)"
    if "polish" in name:
        return "Fase 3: Pulido vs Greedy"
    return run_name


def plot_metric(
    df: pd.DataFrame,
    ylabel: str,
    title: str,
    output_path: str,
    ema_weight: float = 0.85,
) -> None:
    sns.set_theme(style="whitegrid", font_scale=1.1)
    df["Fase"] = df["run"].apply(classify_phase)
    df["smoothed"] = smooth_ema(df["value"].to_numpy(), weight=ema_weight)

    palette = {
        "Fase 1A: vs Random": "#95a5a6",
        "Fase 1B: vs Greedy": "#e67e22",
        "Fase 2: Self-Play (8 Gens)": "#2ecc71",
        "Fase 3: Pulido vs Greedy": "#3498db",
    }

    fig, ax = plt.subplots(figsize=(11, 5.5))

    # Curva cruda semitransparente de fondo
    ax.plot(
        df["step"],
        df["value"],
        color="#bdc3c7",
        alpha=0.35,
        linewidth=1.0,
        label="Valor por rollout (crudo)",
    )

    # Curva suavizada coloreada por fase
    for phase, group in df.groupby("Fase", sort=False):
        color = palette.get(str(phase), "#34495e")
        ax.plot(
            group["step"],
            group["smoothed"],
            color=color,
            linewidth=2.4,
            label=str(phase),
        )

    # Líneas verticales en las transiciones de fase
    phase_starts = df.groupby("Fase", sort=False)["step"].min().tolist()
    for start_step in phase_starts[1:]:
        ax.axvline(x=start_step, color="#7f8c8d", linestyle="--", linewidth=1.1, alpha=0.7)

    # Formato limpio del eje X en millones (ej. 1.5M, 4.0M, 9.0M)
    ax.xaxis.set_major_formatter(
        ticker.FuncFormatter(lambda x, _: f"{x / 1e6:.1f}M" if x >= 1e6 else f"{int(x / 1e3)}k")
    )

    ax.set_xlabel("Pasos de Entrenamiento (Timesteps)")
    ax.set_ylabel(ylabel)
    ax.set_title(title, pad=14, fontweight="bold")
    ax.legend(loc="lower right", frameon=True)

    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()


def main():
    os.makedirs("results", exist_ok=True)
    log_dir = "logs_tensorboard"

    print("Leyendo métricas desde TensorBoard...")
    df_rew = load_all_tensorboard_scalars(log_dir, "rollout/ep_rew_mean")
    df_rew.to_csv("results/convergence_reward.csv", index=False)
    plot_metric(
        df_rew,
        ylabel="Recompensa Media por Episodio",
        title="Curva de Convergencia (Recompensa Promedio por Episodio)",
        output_path="results/4_convergence_reward.png",
        ema_weight=0.85,
    )

    df_len = load_all_tensorboard_scalars(log_dir, "rollout/ep_len_mean")
    plot_metric(
        df_len,
        ylabel="Turnos Promedio por Episodio",
        title="Evolución de la Duración de Combates Durante el Entrenamiento",
        output_path="results/5_convergence_ep_len.png",
        ema_weight=0.85,
    )

    print("Gráficos exportados exitosamente:")
    print("  - results/4_convergence_reward.png")
    print("  - results/5_convergence_ep_len.png")


if __name__ == "__main__":
    main()