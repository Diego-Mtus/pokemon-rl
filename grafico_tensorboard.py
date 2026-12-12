import glob
import os
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
import pandas as pd
import seaborn as sns
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator


def smooth_ema(values: np.ndarray, weight: float = 0.85) -> np.ndarray:
    if len(values) == 0:
        return values
    smoothed = np.zeros_like(values, dtype=np.float64)
    smoothed[0] = values[0]
    for i in range(1, len(values)):
        smoothed[i] = smoothed[i - 1] * weight + (1.0 - weight) * values[i]
    return smoothed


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

    return pd.DataFrame(records)


def classify_phase(run_name: str) -> str:
    name = run_name.lower()
    if "random" in name:
        return "Fase 1A: vs Random"
    if "2_vs_greedy" in name:
        return "Fase 1B: vs Greedy"
    if "selfplay" in name:
        return "Fase 2: Self-Play Secuencial (8 Gens)"
    if "3_polish" in name:
        return "Fase 3: Pulido vs Greedy (v1)"
    if "anchorgreedy" in name:
        return "SP-C: Ancla vs Greedy"
    if "pool_" in name:
        return "FS-C: Pool Self-Play"
    if "fsp_final_polish" in name:
        return "FS-C: Pulido Final vs Greedy"
    return run_name


def filter_experiment_branch(df: pd.DataFrame, branch: str) -> pd.DataFrame:
    name_lower = df["run"].str.lower()
    is_base = name_lower.str.contains("random|2_vs_greedy")
    is_fsp = name_lower.str.contains("fsp_")

    if branch == "v1":
        sub = df[~is_fsp].copy()
    elif branch == "fsp":
        sub = df[is_base | is_fsp].copy()
    else:
        raise ValueError(f"Rama desconocida: {branch}")

    return sub.sort_values("step").drop_duplicates(subset=["step"], keep="last").reset_index(drop=True)


def plot_metric(
    df: pd.DataFrame,
    ylabel: str,
    title: str,
    output_path: str,
    ema_weight: float = 0.85,
) -> None:
    if df.empty:
        return

    sns.set_theme(style="whitegrid", font_scale=1.1)
    df = df.copy()
    df["Fase"] = df["run"].apply(classify_phase)
    df["smoothed"] = smooth_ema(df["value"].to_numpy(), weight=ema_weight)
    df["block_id"] = (df["Fase"] != df["Fase"].shift(1)).cumsum()

    palette = {
        "Fase 1A: vs Random": "#95a5a6",
        "Fase 1B: vs Greedy": "#e67e22",
        "Fase 2: Self-Play Secuencial (8 Gens)": "#9b59b6",
        "Fase 3: Pulido vs Greedy (v1)": "#3498db",
        "SP-C: Ancla vs Greedy": "#e74c3c",
        "SP-C: Pool Self-Play": "#2ecc71",
        "SP-C: Pulido Final vs Greedy": "#1abc9c",
    }

    fig, ax = plt.subplots(figsize=(11, 5.5))

    ax.plot(
        df["step"],
        df["value"],
        color="#bdc3c7",
        alpha=0.35,
        linewidth=1.0,
        label="Valor por rollout (crudo)",
    )

    seen_labels = set()
    for (_, phase), group in df.groupby(["block_id", "Fase"], sort=False):
        phase_str = str(phase)
        label = phase_str if phase_str not in seen_labels else None
        seen_labels.add(phase_str)
        ax.plot(
            group["step"],
            group["smoothed"],
            color=palette.get(phase_str, "#34495e"),
            linewidth=2.4,
            label=label,
        )

    # Líneas verticales solo en cambios reales de fase
    phase_changes = df[df["Fase"] != df["Fase"].shift(1)]["step"].tolist()
    for start_step in phase_changes[1:]:
        ax.axvline(x=start_step, color="#7f8c8d", linestyle="--", linewidth=0.9, alpha=0.55)

    ax.xaxis.set_major_formatter(
        ticker.FuncFormatter(lambda x, _: f"{x / 1e6:.1f}M" if x >= 1e6 else f"{int(x / 1e3)}k")
    )

    ax.set_xlabel("Pasos de Entrenamiento (Timesteps)")
    ax.set_ylabel(ylabel)
    ax.set_title(title, pad=14, fontweight="bold")
    ax.legend(loc="lower right", frameon=True, fontsize=9.5)

    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()


def main():
    os.makedirs("results", exist_ok=True)
    log_dir = "logs_tensorboard"

    print("Leyendo métricas desde TensorBoard...")
    raw_rew = load_all_tensorboard_scalars(log_dir, "rollout/ep_rew_mean")
    raw_len = load_all_tensorboard_scalars(log_dir, "rollout/ep_len_mean")

    # Rama original (Self-Play secuencial 9M)
    df_rew_v1 = filter_experiment_branch(raw_rew, "v1")
    df_rew_v1.to_csv("results/convergence_reward_v1.csv", index=False)
    plot_metric(
        df_rew_v1,
        ylabel="Recompensa Media por Episodio",
        title="Convergencia de versión 1: Usando Self-Play Secuencial (9M pasos)",
        output_path="results/4a_convergence_reward_v1.png",
    )

    # Rama nueva (Self-Play con ancla Greedy en ciclos)
    df_rew_fsp = filter_experiment_branch(raw_rew, "fsp")
    if df_rew_fsp["run"].str.lower().str.contains("fsp_").any():
        df_rew_fsp.to_csv("results/convergence_reward_fsp.csv", index=False)
        plot_metric(
            df_rew_fsp,
            ylabel="Recompensa Media por Episodio",
            title="Convergencia de versión 2: Usando Self-Play cíclico con Greedy (4.2M pasos)",
            output_path="results/4b_convergence_reward_v2.png",
        )

    df_len_fsp = filter_experiment_branch(raw_len, "fsp")
    plot_metric(
        df_len_fsp,
        ylabel="Turnos Promedio por Episodio",
        title="Evolución de Duración de Combates (Self-Play cíclico con Greedy)",
        output_path="results/5_convergence_ep_len.png",
    )

    print("Gráficos exportados exitosamente en 'results/'.")


if __name__ == "__main__":
    main()