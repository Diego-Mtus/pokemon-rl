## DISEÑO DE FUNCIÓN DE RECOMPENSA
Objetivo: Evitar que el agente RL se comporte como un greedy y lograr que aprenda curación, cambios tácticos, boosts y manejo de estados alterados.

Componentes de la recompensa por paso (turno t):
1. Recompensa Terminal (Victory/Defeat):
   - Ganar el combate: +15.0
   - Perder el combate: -15.0

2. Diferencial Neto de vida del Equipo Completo:
   - Calcular la suma de HP porcentual de los 6 Pokémon propios y de los 6 Pokémon rivales entre el turno t-1 y el turno t.
   - Recompensa = ((HP_propio_t - HP_propio_t-1) - (HP_rival_t - HP_rival_t-1)) * 2.0
   - Efecto: Premia tanto hacer daño como curarse (ej. Recover/Roost) o hacer un cambio defensivo que mitigue daño recibido.

3. Conteo de Pokémon Debilitados:
   - Debilitar un Pokémon rival: +1.5
   - Perder un Pokémon propio: -1.5

4. Estados Alterados y Boosts de Estadísticas (con medidas para evitar spam):
   - Aplicar estado alterado al rival (quemadura, parálisis, sueño, veneno/tóxico, congelación): +0.25 (solo al aplicarse por primera vez).
   - Recibir estado alterado propio: -0.25.
   - Diferencial de boosts positivos activos en cancha (ej. Swords Dance, Nasty Plot, Dragon Dance): +0.05 por nivel neto ganado respecto al turno anterior (topeado para evitar bucles infinitos).

5. Penalización por Ineficiencia y Bucles:
   - Penalización por turno transcurrido (Time penalty): -0.02 por turno para incentivar cerrar partidas rápido y evitar cambios infinitos.
   - Penalización por golpear una inmunidad (multiplicador == 0.0, ej. Tierra contra Volador): -0.5.