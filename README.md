# Proyecto de aprendizaje por refuerzo: Pokémon Showdown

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
