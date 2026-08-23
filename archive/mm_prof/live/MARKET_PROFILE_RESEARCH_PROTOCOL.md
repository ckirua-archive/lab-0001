# Market Profile Research Protocol v1

Estado: `active`

Fecha de congelación inicial: 2026-08-13

## Alcance y objetivo

El estudio inicial se limita a **BTCUSDT, Binance USD-M Futures (UM)**. Su objetivo es
determinar si estado y eventos de Market Profile aportan EV operable neto de costes, primero
en un event-book taker y sólo después como condicionante maker/inventory.

El caso económico primario es **8 bps taker round-trip**. Sensibilidades adicionales son
secundarias y no sustituyen el verdict del caso primario.

Los tracks **scalp** y **swing** se investigan por separado: tienen datasets, horizontes,
folds, métricas, candidatas y artefactos distintos. No se agrupan para rescatar un resultado.

## Contrato temporal no-lookahead

Cada feature/evento/label debe conservar:

- `source_ts`: timestamp económico de la observación fuente.
- `known_ts`: primer instante en que el pipeline habría podido conocerla.
- `event_ts`: instante de decisión o cierre causal del evento.
- `label_start_ts`: primera observación admisible para medir el outcome.

La invariancia obligatoria es:

`source_ts <= known_ts <= event_ts < label_start_ts`

Consecuencias:

1. Una feature con `known_ts > event_ts` es inválida aunque su `source_ts` sea anterior.
2. Un label con `label_start_ts <= event_ts` es inválido.
3. Publicaciones al cierre pueden usarse sólo cuando su `known_ts` refleje ese cierre y el
   evento ocurra en o después.
4. As-of joins usan `known_ts <= event_ts`; nunca el timestamp nominal por comodidad.
5. Reprocesar datos tardíos no puede reescribir el estado que una decisión histórica conocía.
6. Tests de prefix-invariance deben demostrar que añadir futuro no cambia outputs pasados.

## Datos, splits y holdout

- El periodo histórico **2026-07-11..2026-08-09, inclusive, está contaminado/observado**
  para esta investigación amplia. Puede usarse como desarrollo/diagnóstico con esa marca,
  pero no como confirmación final.
- Se reserva como holdout honesto una ventana futura de **30–45 días completos**, posterior
  a 2026-08-09; no puede comenzar antes de 2026-08-10 00:00:00 UTC.
- Hasta disponer y evaluar ese periodo, ninguna candidata puede superar el estado
  `frozen_pending_holdout`.
- El holdout futuro se evalúa una sola vez con especificaciones y hashes congelados. No hay
  retuning, selección post-hoc ni sustitución de candidatas tras verlo.
- Pueden llegar al holdout **como máximo 3 candidatas globales**, sumando scalp y swing.

La validación de desarrollo usa walk-forward cronológico purgado. El purge debe ser al menos
el horizonte máximo del label de cada track. El embargo preliminar es 24 horas y puede
aumentarse antes de generar labels, nunca reducirse después de observar outcomes. Todos los
fits (normalización, bins, thresholds, modelos y sizing) ocurren dentro del train fold.

## Separación de tracks

### Scalp

- Hipótesis y labels intradía; horizonte máximo v1 preliminar: 4 horas.
- Purge preliminar mínimo: 4 horas.
- Embargo preliminar: 24 horas.
- Event-book y límites de overlap propios.

### Swing

- Hipótesis multi-sesión; horizonte máximo v1 preliminar: 5 días.
- Purge preliminar mínimo: 5 días.
- Embargo preliminar: 24 horas.
- Event-book y límites de overlap propios.

Los horizontes definitivos y mínimos de muestra deben congelarse antes de Fase 5.

## Artefactos y reproducibilidad

Cada dataset, fold, resultado y candidata congelada debe incluir:

- `schema_version` y `contract_version`;
- `code_version` identificable;
- hash SHA-256 de la configuración canónica;
- hash o manifest de inputs;
- rango temporal, universo, track y coste;
- timestamps de creación y estado de investigación;
- lista de features/labels y sus reglas temporales.

Cambiar schema, semántica temporal o configuración crea una nueva versión; no sobrescribe v1.

## Gates y kill criteria

Una rama/candidata se mata o bloquea cuando aplica cualquiera:

- violación temporal no explicada o join causalmente ambiguo;
- artefacto no reproducible por schema/config/input hashes;
- cobertura o número de eventos por debajo del mínimo pre-registrado;
- EV neto medio <= 0 con 8 bps taker RT;
- intervalo bootstrap pre-registrado de la media neta incluye 0;
- edge depende materialmente de un único fold, semana o régimen;
- drawdown, turnover, exposición o concentración exceden límites congelados;
- event-book no conserva reglas congeladas de overlap, entrada y costes;
- candidata elegida directa o indirectamente usando el holdout futuro;
- más de 3 candidatas globales propuestas para holdout;
- en holdout, número de trades inferior al mínimo congelado o fallo de cualquier criterio
  primario: verdict `holdout_failed`, sin retuning sobre esa ventana.

Un resultado con muestra insuficiente es `insufficient_data`, no evidencia positiva ni negativa.

## Estados y promoción

Ruta permitida:

`development -> candidate -> frozen_pending_holdout -> holdout_passed|holdout_failed`

No se permite declarar `validated`, `production_ready` o equivalente antes de un
`holdout_passed`. Incluso tras ese pass, maker/inventory requiere simulación e integración
shadow separadas porque EV taker no demuestra fill quality maker.

## Cambios al protocolo

Toda modificación se registra antes de ejecutar el análisis afectado en el Decision log de
`MARKET_PROFILE_AUTOMATION_PLAN.md`, con nueva versión si cambia una regla causal, split,
coste primario, presupuesto de candidatas o kill criterion.

