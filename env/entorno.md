## Diseño del Entorno

### Espacio de Acciones (action_space):

En SinglesEnv de poke-env 0.17.0 para Gen 9, el espacio de acciones estándar tiene 26 acciones discretas (4 movimientos normales, 4 con Teracristalización, más variantes de Mega/Z/Dynamax que poke-env mapea internamente y 6 cambios). El método action_to_order de SinglesEnv ya traduce cualquier acción inválida o no disponible a una acción válida automáticamente sin crashear el servidor.

### Espacio de Observación (observation_space | Vector de 56 floats):

* Movimientos disponibles (12 valores): Para cada uno de los 4 movimientos: potencia base normalizada (`base_power / 100.0`), multiplicador de efectividad contra el rival (`0..4`) y si tiene STAB (`0` o `1`).
* Salud (HP) (2 valores): HP porcentual de nuestro Pokémon activo y del rival activo (`0..1`).
* Equipo restante (2 valores): Proporción de Pokémon vivos en nuestro equipo y en el equipo rival (`0..1`).
* Boosts de estadísticas (10 valores): Los 5 boosts principales (`atk`, `def`, `spa`, `spd`, `spe`) normalizados (`-1..1`) para nuestro Pokémon activo y los 5 del rival.
* Estados alterados generales (2 valores): Indicador binario (`0` o `1`) de si nuestro Pokémon activo o el rival activo sufren algún estado alterado.

* Categoría y prioridad de movimientos (8 valores): Para cada uno de los 4 movimientos disponibles: categoría del ataque (`0.33` físico, `0.66` especial, `1.0` estado) y prioridad normalizada (`-1..1`).
* Detalle de estados alterados (6 valores): Codificación *one-hot* de `[Quemadura/Veneno/Tóxico, Parálisis, Sueño/Congelación]` (3 valores para nuestro Pokémon activo y 3 para el rival activo).
* Velocidad relativa y amenaza ofensiva (2 valores): Ratio de velocidad efectiva (`mi_spe / (mi_spe + opp_spe)`, ajustado por *boosts* y parálisis) y el multiplicador máximo de daño (`0..4`) que los tipos del rival activo ejercen sobre nuestro Pokémon activo.
* Entry Hazards en campo (4 valores): Presencia de Stealth Rock (`0` o `1`) y capas acumuladas de Spikes (`0..1`) tanto en nuestro lado del campo como en el del rival.
* Estado de la banca disponible (8 valores): Para hasta 4 Pokémon disponibles para cambio (`available_switches`): su fracción de HP actual (`0..1`) y su multiplicador defensivo máximo (`0..4`) frente a los tipos del Pokémon rival activo.

### Función de Recompensa (calc_reward):

Está explicado en su propio archivo MD.