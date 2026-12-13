# Proyecto de aprendizaje por refuerzo: Pokémon Showdown

### Esta rama es una actualización del proyecto considerando un campo de observación más grande (de 28 a 56). Estos cambios están definidos en `env/entorno.md`

## Requisitos previos
* **Python:** 3.10 o superior
* **Node.js:** v18 o superior (necesario para ejecutar el servidor local de Pokémon Showdown)

## Instalación y ejecución

El entorno requiere ejecutar el servidor de simulación y el cliente de Python en dos terminales separadas.

### 1. Configurar y levantar el servidor local (Terminal 1)

Clona el repositorio oficial de Pokémon Showdown, instala sus dependencias e inicia el servidor en modo local:

```bash
git clone https://github.com/smogon/pokemon-showdown.git
cd pokemon-showdown
npm install
cp config/config-example.js config/config.js
node pokemon-showdown start --no-security
```

### 2. Configurar el entorno de Python (Terminal 2)

En una segunda terminal, clona este repositorio, entra a la carpeta del proyecto y crea el entorno virtual:

```bash
git clone [https://github.com/tu-usuario/pokemon-rl-project.git](https://github.com/tu-usuario/pokemon-rl-project.git)
cd pokemon-rl-project
python -m venv venv
```

#### Activa el entorno virtual
* Para windows:
```bash
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
.\venv\Scripts\activate
```

* Para linux:
```bash
source venv/bin/activate
```

#### Instalar dependencias
```bash
pip install --upgrade pip
pip install poke-env gymnasium "stable-baselines3[extra]" sb3-contrib
pip install matplotlib seaborn pandas
```

### 3. Entrenar el agente (Terminal 2)

Con el servidor de Pokémon Showdown activo en la Terminal 1 y el entorno virtual activado en la Terminal 2, ejecuta una prueba rápida del entorno:

```bash
python test_train_smoke.py
```

Para iniciar el entrenamiento completo basado en PPO y self-play:

```bash
python train.py
```

El entrenamiento se ejecuta durante aproximadamente 9,000,000 pasos y guarda el modelo campeón y sus versiones intermedias en la carpeta `models/`. Los checkpoints periódicos se guardan en `models/checkpoints/`.

También puedes entrenar una segunda versión con self-play focalizado (FSP), cargando como base `models/ppo_phase1_greedy`:

```bash
python train_champion.py
```

Esta ejecución guarda el nuevo campeón en `models/ppo_final_champion_v2.zip`.


#### Consultar el progreso en TensorBoard

En otra terminal activada con el entorno virtual, puedes visualizar las recompensas y las duraciones de los episodios:

```bash
tensorboard --logdir logs_tensorboard
```

Abre `http://localhost:6006` en el navegador.

### 4. Ejecutar el torneo

El torneo compara el modelo aleatorio, el agente greedy y los campeones PPO disponibles. El servidor de Pokémon Showdown debe seguir activo en la Terminal 1.

Con el entorno virtual activado en la Terminal 2, ejecuta:

```bash
python torneo_evaluacion.py
```

El torneo realiza 2,000 partidas por cada enfrentamiento (20,000 partidas en total) y utiliza los siguientes modelos:

* `models/ppo_phase1_greedy.zip`
* `models/ppo_final_champion.zip`
* `models/ppo_final_champion_v2.zip`

Las métricas y los gráficos se generan en la carpeta `results/`:

* `results/tournament_metrics.csv`
* `results/1_winrate_heatmap.png`
* `results/2_overall_winrate.png`
* `results/3_avg_turns_comparison.png`

Para generar también los gráficos de convergencia a partir de los logs guardados:

```bash
python grafico_tensorboard.py
```
