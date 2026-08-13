# Market Profile Automation Plan

Estado global: `closed_no_candidate`

Última actualización: 2026-08-13

## Objetivo y regla causal

Construir y evaluar una pila de investigación Market Profile para BTCUSDT UM que convierta
estado de mercado disponible en tiempo real en eventos reproducibles, labels futuros,
evaluación walk-forward y, sólo tras superar gates, decisiones maker/inventory.

Regla no-lookahead obligatoria:

`source_ts <= known_ts <= event_ts < label_start_ts`

- Ninguna feature puede usar información cuyo `known_ts` sea posterior al `event_ts`.
- Ningún label puede comenzar en o antes del `event_ts`.
- Ajustes, thresholds y selección de candidatas se hacen sólo con folds de desarrollo.
- El periodo 2026-07-11..2026-08-09 ya fue observado y no es holdout válido para este estudio.
- El máximo estado antes de adquirir 30–45 días futuros posteriores a 2026-08-09 es
  `frozen_pending_holdout`.

## Arquitectura objetivo

`estado causal -> eventos/labels -> estudios F5 -> purged walk-forward -> event-book -> maker/inventory`

1. **Estado causal:** snapshots, IB, perfiles, zonas y contexto conocidos a cada instante.
2. **Eventos/labels:** detecciones inmutables separadas de outcomes estrictamente futuros.
3. **Walk-forward/event-book:** selección OOS purgada y replay sin solapamientos artificiales.
4. **Maker/inventory:** traducción de EV validado a cotización, skew y límites de inventario.

## Estados permitidos

- `not_started`: no se ha iniciado trabajo.
- `in_progress`: trabajo activo, sin gate superado.
- `blocked`: depende de datos o decisión externa documentada.
- `done`: entregables y tests de la fase completados.
- `killed`: kill criterion activado; no se promueve esa rama.
- `frozen_pending_holdout`: especificación congelada; espera holdout futuro válido.
- `holdout_passed` / `holdout_failed`: resultado final de la evaluación única.
- `partial_killed_no_candidate`: validación parcial ejecutada, pero sin candidata válida que
  permita completar selección/promoción.
- `SKIPPED_BY_GATE`: fase no ejecutada porque un gate anterior cerró la rama.

## Fase 0 — Bootstrap y protocolo (`done`)

- [x] Crear y aprobar `MARKET_PROFILE_RESEARCH_PROTOCOL.md`.
- [x] Crear configuración versionada `configs/market_profile_study_v1.toml`.
- [x] Implementar contratos temporales/split en `mm_prof/research/profile_contracts.py`.
- [x] Añadir tests sintéticos en `tests/test_profile_contracts.py`.
- [x] Validar timestamps válidos, inválidos y boundary equality.
- [x] Validar política de split/holdout y máximo de candidatas.
- [x] Validar hash determinista de configuración/metadata.
- [x] Ejecutar pytest nuevo y tests relacionados razonablemente rápidos.
- [x] Registrar decisiones iniciales y resultado real de tests.

Gate F0: protocolo, config y contratos importables; tests relevantes verdes.

## Fase 1 — Snapshots causales e Initial Balance (`done`)

- [x] Definir schema `profile_snapshots.v1` con `source_ts`, `known_ts` y `event_ts`.
- [x] Implementar snapshots incrementales sin recalcular con trades futuros.
- [x] Implementar IB por sesión y publicar sólo métricas conocidas hasta cada corte.
- [x] Crear `data/research/market_profile/profile_snapshots.parquet` con manifest y hashes.
- [x] Añadir fixtures sintéticos para sesiones parciales, límites UTC y datos tardíos.
- [x] Añadir tests prefix-invariance y replay incremental == batch truncado.
- [x] Producir artefacto QA `data/research/profile_snapshots_v1_qa.json`.

Gate F1: igualdad causal por prefijos, timestamps válidos y cobertura/duplicados documentados.

## Fase 2 — Zones, gaps y tails (`done`)

- [x] Diferir/excluir HVN/LVN de v1; no se sintetizan sin geometría pre-registrada.
- [x] Implementar creación/versionado de NPOC, separación de VA y tails usando perfiles cerrados.
- [x] Derivar histogramas TPO/volumen causales desde trades al cierre de cada sesión.
- [x] Separar `create_ts`, `known_ts`, primer touch, partial fill y full fill.
- [x] Crear `zone_definitions.parquet`, `zone_state_history.parquet` y manifest versionado.
- [x] Añadir tests de gaps, tails, lifecycle, igualdad de boundaries y late data.
- [x] Producir artefacto QA `data/research/profile_zones_v1_qa.json`.

Gate F2: lifecycle reproducible y causal superado para los tipos v1 construidos. HVN/LVN
quedan fuera de alcance/deferidos y no bloquean NPOC, separación VA, tails ni referencias IB.
Los micro-skips del tape no se promueven como gaps estructurales.

## Fase 3 — Ontología y catálogo de eventos (`done`)

- [x] Definir schema común e identidad estable para eventos/hypótesis.
- [x] Implementar as-of causal de snapshot y estado de zona.
- [x] Separar magnet, first-touch, rejection candidate y acceptance confirmada.
- [x] Separar familias NPOC, tails, VA separation e IB sin filtrar por outcome.
- [x] Crear `profile_events.parquet` con schema/config/input hashes y manifest.
- [x] Añadir tests de future poisoning, deduplicación, first-touch y confirmación causal.

Gate F3: 4.978 eventos reales, cero duplicados y cero violaciones temporales.

## Fase 4 — Labels, costes e intrabar (`done`)

- [x] Congelar targets 80/90/95%, 90% primario, stop y entrada al emitir evento.
- [x] Implementar first-hit ordenado, tie adverso y fallback OHLC ambiguo marcado.
- [x] Implementar target-before-stop, censura, MFE/MAE y neto a 8 bps.
- [x] Implementar post-touch, penetración, aceptación y rechazo.
- [x] Mantener horizontes scalp 4h y swing 5d separados.
- [x] Crear `profile_event_labels.parquet` con hashes, manifest y QA.
- [x] Añadir tests label-only future dependence, ordering, ties y no-lookahead.

Gate F4: 4.978 labels reales, cero violaciones temporales y costes/censura explícitos.

## Fase 5 — Estudios causales y arbitraje de leakage (`done`)

- [x] Ejecutar magnet/time-to-touch con placebos label-blind y gates OOS.
- [x] Ejecutar reacción first-touch/acceptance sin promover rechazo no confirmado.
- [x] Ejecutar estudios especializados por familia/track y registrar métricas.
- [x] Realizar arbitraje independiente de leakage/semántica.
- [x] Preservar el artefacto especializado histórico y emitir override de referee.
- [x] Bloquear en código promociones sin timestamp causal de entrada.

Gate F5: estudios y referee completados. Magnet y reacción terminan `no_trade`; las dos
promociones históricas `volume_tail.rejection` quedan invalidadas. Cero candidatas autorizadas
para selección o event-book.

## Fase 6 — Purged walk-forward (`partial_killed_no_candidate`)

- [x] Generar folds cronológicos separados para scalp y swing dentro de los tres estudios.
- [x] Aplicar purge >= horizonte máximo del label y embargo de 24h en los estudios.
- [x] Mantener transforms/modelos fuera del camino de promoción o train-only donde aplicaba.
- [x] Registrar métricas por fold/familia e intervalos bootstrap por clusters.
- [x] Ejecutar baselines/placebos de los estudios y someterlos al referee independiente.
- [ ] Crear `data/research/profile_walk_forward_v1.json`.
- [ ] Completar una selección de candidatas: imposible, porque el referee dejó cero válidas.

Gate F6: **cerrado sin pass**. La infraestructura de purged CV/bootstrap/referee sí se ejecutó
dentro de `magnet_time_to_touch_v1.json`, `profile_reaction_study_v1.json` y
`profile_specialized_study_v1.json`; no se completó un artefacto walk-forward agregado ni una
selección porque ninguna hipótesis sobrevivió los gates causales/económicos.

## Fase 7 — Selección y congelación (`SKIPPED_BY_GATE`)

- [ ] Comparar reglas simples antes de modelos con mayor capacidad.
- [ ] Aplicar corrección por multiplicidad/registro completo de intentos.
- [ ] Seleccionar como máximo 3 candidatas globales entre scalp y swing.
- [ ] Congelar features, thresholds, sizing, costes, código y config hashes.
- [ ] Ejecutar revisión independiente de leakage.
- [ ] Emitir specs bajo `data/research/frozen_candidates_v1/`.
- [ ] Cambiar estado únicamente a `frozen_pending_holdout`.

Gate F7: máximo 3 candidatas, revisión causal aprobada y ninguna consulta al holdout futuro.
No ejecutada: Gate 4 de promoción produjo **0 candidatas válidas**. No hubo tune de event-book,
congelación de candidata ni specs en `frozen_candidates_v1/`.

## Fase 8 — Event-book y stress tests (`SKIPPED_BY_GATE`)

- [ ] Implementar replay de eventos con una política explícita de overlap/prioridad.
- [ ] Separar event-book scalp y swing.
- [ ] Simular 8 bps taker RT primario y stresses de costes/slippage.
- [ ] Medir PnL, mean trade, CI, drawdown, turnover, exposición y concentración.
- [ ] Ejecutar bootstrap por bloques y sensibilidad a retraso de entrada.
- [ ] Crear `data/research/profile_event_book_v1.json`.

Gate F8: resultados netos robustos; ninguna mejora basada en reabrir selección.
No ejecutada: sin candidata de F7 no hubo event-book, simulación adicional ni stress de estrategia.

## Fase 9 — Holdout futuro único (`SKIPPED_BY_GATE`)

- [ ] Adquirir 30–45 días completos posteriores a 2026-08-09.
- [ ] Verificar que esos datos no se usaron en desarrollo ni QA dirigido por outcomes.
- [ ] Aplicar una sola vez las candidatas congeladas sin retuning.
- [ ] Emitir artefacto inmutable con hashes y verdict por candidata.
- [ ] Marcar `holdout_passed` o `holdout_failed`; no reciclar el periodo.

Gate F9: sólo pasa una candidata que cumple todos los kill criteria pre-registrados.
No ejecutada: `holdout_touched=false`. El holdout válido posterior a 2026-08-09 permanece
intacto y todavía no está disponible/adquirido para esta v1.

## Fase 10 — Maker/inventory y shadow (`SKIPPED_BY_GATE`)

- [ ] Traducir sólo señales aprobadas a fair-value lean/skew maker.
- [ ] Definir límites de posición, pérdida, stale state y circuit breakers.
- [ ] Modelar fill probability/adverse selection sin confundir taker EV con maker EV.
- [ ] Ejecutar simulación maker e integración shadow sin capital.
- [ ] Comparar contra baseline maker sin Market Profile.
- [ ] Crear spec, dashboard/artefactos y runbook de rollback.

Gate F10: mejora maker incremental neta y límites operativos satisfechos; si no, no desplegar.
No ejecutada: no se construyó maker, target de inventario, shadow deployment ni traducción de
señal, porque no existe señal Market Profile aprobada.

## Gates globales y kill criteria

- **Leakage:** cualquier violación no explicada de la regla temporal mata el artefacto afectado.
- **Datos:** schema/hash no reproducible, timestamps ambiguos o cobertura insuficiente bloquean promoción.
- **Soporte:** muestras por debajo de mínimos pre-registrados se clasifican como insuficientes, no edge.
- **EV:** media neta <= 0 a 8 bps RT mata la candidata.
- **Incertidumbre:** intervalo bootstrap pre-registrado que incluya 0 mata la candidata.
- **Robustez:** edge concentrado en un fold, semana o régimen sin justificación mata la candidata.
- **Riesgo:** drawdown, turnover o concentración sobre límites congelados mata la candidata.
- **Holdout:** menos del mínimo de trades congelado o fallo de cualquier criterio primario implica
  `holdout_failed`; no se retunea sobre ese periodo.
- **Research budget:** más de 3 candidatas globales al holdout está prohibido.

Los umbrales numéricos aún no fijados deben registrarse antes de producir labels o evaluar
outcomes; no pueden elegirse después de observar el resultado relevante.

## DAG y paralelización

```text
F0 -> F1 snapshots/IB -> F2 zones -> F3 eventos -> F4 labels
                                              └-> F5 estudios/referee
                                                  -> F6 parcial, 0 candidatas
                                                  -> F7–F10 SKIPPED_BY_GATE
```

- F1 y F2 pueden arrancar en paralelo tras F0.
- Dentro de F4–F6, scalp y swing pueden ejecutarse en paralelo, con datasets y registros separados.
- Baselines/placebos pueden correr en paralelo por fold una vez congelada la definición del fold.
- F3 espera los schemas estables de F1 y F2; F7 espera todos los estudios candidatos.
- F9 es estrictamente secuencial y único; F10 depende de un pass real de F9.

## Decision log

| ID | Fecha | Estado | Decisión | Motivo / evidencia |
|---|---|---|---|---|
| D-0001 | 2026-08-13 | accepted | Universo inicial BTCUSDT UM | Limita grados de libertad y coincide con los datos actuales. |
| D-0002 | 2026-08-13 | accepted | Coste primario 8 bps taker RT | Haircut conservador y comparable con investigación previa. |
| D-0003 | 2026-08-13 | accepted | Config v1 en TOML | `tomllib` está en Python 3.11; evita añadir parser YAML. |
| D-0004 | 2026-08-13 | accepted | 2026-07-11..2026-08-09 se considera observado | No puede servir de holdout honesto para el estudio amplio. |
| D-0005 | 2026-08-13 | accepted | Máximo estado previo al nuevo holdout: `frozen_pending_holdout` | Evita afirmar validación final con datos contaminados. |
| D-0006 | 2026-08-13 | verified | Gate F0 superado | 21 tests nuevos/relacionados pasaron; sin errores de lint en archivos Python nuevos. |
| D-0007 | 2026-08-13 | superseded | Consolidar eventos en F3 y labels en F4 | El slot legacy de labels se retiró; D-0016 reutiliza F5 para los estudios causales y el arbitraje. |
| D-0008 | 2026-08-13 | verified | Gate F1 superado | 13.920 snapshots, 30 sesiones/familia, cero duplicados/NaN/violaciones. |
| D-0009 | 2026-08-13 | deferred | HVN/LVN se excluyen de v1 | No existe detector/geometría congelada; inventar umbrales tras ver perfiles violaría el protocolo, pero no bloquea los tipos de zona v1 completados. |
| D-0010 | 2026-08-13 | accepted | Excluir micro-skips como trade gaps estructurales | 5.476.790 saltos inter-print no representan gaps honestos en BTC 24/7; se registran cero gaps. |
| D-0011 | 2026-08-13 | verified | Gates F3/F4 superados | 4.978 eventos y labels reales, 133 tests verdes, cero violaciones temporales. |
| D-0012 | 2026-08-13 | verified | Magnet/time-to-touch termina sin candidata | Todos los gates fallan; artefacto `magnet_time_to_touch_v1.json`, sin acceso a holdout. |
| D-0013 | 2026-08-13 | verified | Reacción termina `kill_no_trade` | Excluye 1.292 `rejection_candidate`; first-touch fades son sólo diagnóstico y acceptance no supera gates. |
| D-0014 | 2026-08-13 | invalidated | Matar dos promociones `volume_tail.rejection` | `rejection_candidate` se emite al first touch sin `rejection_known_ts`; los +53,80/+50,00 bps son outcome de un fade no confirmado, no entrada de rechazo causal. |
| D-0015 | 2026-08-13 | accepted | Override de referee preserva el artefacto histórico | `profile_specialized_study_v1.referee_override.json` fija `no_trade`; no se reescribe silenciosamente el resultado original. |
| D-0016 | 2026-08-13 | verified | F5 completada sin candidata para F7 | Review `data/research/market_profile/MARKET_PROFILE_LEAKAGE_REVIEW.md`; 56 tests causales/relacionados pasaron. |
| D-0017 | 2026-08-13 | failed | Gate 4 de promoción: cero candidatas válidas | Magnet y reacción terminaron sin trade; las promociones scalp/swing `volume_tail.rejection` (+53,7970/+49,9959 bps netos históricos a 8 bps) fueron invalidadas por no tener confirmación causal de rechazo. |
| D-0018 | 2026-08-13 | closed | Cerrar F6 como parcial sin selección | Purged CV, embargo, bootstrap y referee se ejecutaron por estudio; no se creó selección ni `profile_walk_forward_v1.json` porque el conjunto elegible quedó vacío. |
| D-0019 | 2026-08-13 | skipped_by_gate | No ejecutar F7–F10 | Sin candidata: no tune/event-book, holdout, maker, target de inventario ni shadow. `holdout_touched=false`. |
| D-0020 | 2026-08-13 | deferred | Mantener HVN/LVN fuera de v1 | Su geometría sigue sin congelar; no forma parte de los resultados ni se declara completada. |
| D-0021 | 2026-08-13 | closed | Veredicto final v1: no edge tradable demostrado | Memo `MARKET_PROFILE_STUDY.md` y verdict `data/research/market_profile/market_profile_study_verdict_v1.json`; automatización downstream no autorizada. |

## Experiment registry

Añadir una fila antes de ejecutar cada experimento. `Result artifact` queda vacío hasta finalizar.

| ID | Fecha | Track | Hipótesis/config | Train/folds | Estado | Result artifact | Decisión |
|---|---|---|---|---|---|---|---|
| MP-000 | 2026-08-13 | protocol | Bootstrap de contratos v1 | n/a | done | `tests/test_profile_contracts.py` | 21 tests nuevos/relacionados pasaron |
| MP-001 | 2026-08-13 | causal-state | Snapshots/IB y zonas reales; config v1 | n/a | done | `data/research/market_profile/zone_definitions.parquet` | F1/F2 done para tipos v1; HVN/LVN diferidos/excluidos |
| MP-002 | 2026-08-13 | events | Ontología causal sin selección por outcome | n/a | done | `data/research/market_profile/profile_events.parquet` | 4.978 eventos; 0 violaciones |
| MP-003 | 2026-08-13 | labels | 80/90/95%, 8 bps; scalp 4h/swing 5d | n/a | done | `data/research/market_profile/profile_event_labels.parquet` | 4.978 labels; no se ejecutó EV |
| MP-004 | 2026-08-13 | scalp+swing | Magnet/time-to-touch, placebo y 8 bps | 3 folds purgados/track | done | `data/research/market_profile/magnet_time_to_touch_v1.json` | `no_trade`; ningún gate completo |
| MP-005 | 2026-08-13 | scalp+swing | First-touch fade y acceptance causal | 3 folds purgados/track | done | `data/research/market_profile/profile_reaction_study_v1.json` | `kill_no_trade`; 1.292 rechazos sin confirmación excluidos |
| MP-006 | 2026-08-13 | scalp+swing | Estudios especializados por familia | 3 folds purgados/track | invalidated | `data/research/market_profile/profile_specialized_study_v1.json` | Dos promociones históricas inválidas por semántica de entrada |
| MP-007 | 2026-08-13 | referee | Revisión independiente leakage/semántica | n/a | done | `data/research/market_profile/MARKET_PROFILE_LEAKAGE_REVIEW.md` | FAIL global; override `no_trade`; cero candidatas autorizadas F7 |
| MP-008 | 2026-08-13 | referee-override | Invalidar `volume_tail.rejection` scalp/swing | 3 folds purgados/track | killed | `data/research/market_profile/profile_specialized_study_v1.referee_override.json` | +53,7970/+49,9959 bps netos históricos no son trades de rechazo causal; 0 candidatas |
| MP-009 | 2026-08-13 | closure | Cierre consolidado v1 sin tocar holdout | n/a | done | `data/research/market_profile/market_profile_study_verdict_v1.json` | Gate 4 FAIL; F6 parcial; F7–F10 `SKIPPED_BY_GATE` |

