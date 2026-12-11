## Diseño del Entorno

### Espacio de Acciones (action_space):

En SinglesEnv de poke-env 0.17.0 para Gen 9, el espacio de acciones estándar tiene 26 acciones discretas (4 movimientos normales, 4 con Teracristalización, más variantes de Mega/Z/Dynamax que poke-env mapea internamente y 6 cambios). El método action_to_order de SinglesEnv ya traduce cualquier acción inválida o no disponible a una acción válida automáticamente sin crashear el servidor.

### Espacio de Observación (observation_space | Vector de 28 floats):

Movimientos disponibles (12 valores): Para cada uno de los 4 movimientos: potencia base normalizada (0..1), multiplicador de efectividad contra el rival (0..4 normalizado) y si tiene STAB (0 o 1).

Salud (HP) (2 valores): HP porcentual de nuestro Pokémon activo y del rival activo (0..1).

Equipo restante (2 valores): Proporción de Pokémon vivos en nuestro equipo y en el equipo rival (0..1).

Boosts de estadísticas (10 valores): Los 5 boosts principales (atk, def, spa, spd, spe) normalizados (-1..1) para nuestro Pokémon activo y los 5 del rival.

Estados alterados (2 valores): Si nuestro Pokémon activo tiene estado alterado (0 o 1) y si el rival activo tiene estado (0 o 1).

### Función de Recompensa (calc_reward):

Está explicado en su propio archivo MD.