# LIMITATIONS — v1.0-audit

## Deudas diferidas (verificables, con issue)

| # | Deuda | Naturaleza | Issue |
|---|---|---|---|
| 1 | Mock bank regenera telemetría por request | Debería hacer lookup de `SYNTHETIC_IOT_CSV` por `CLIENTNUM`. Hoy el ruido `rng.normal(0,1,n)` depende del tamaño del lote | #10 |
| 2 | `deny_unknown_fields` en payload | Campos no declarados en el contrato se aceptan hoy. Endurecimiento nuevo, no cierre de afirmación existente | #11 |
| 3 | Threshold-leakage | `optimize_threshold` recibe `X_train_ready` pre-SMOTE, pero el scaler exterior se ajustó sobre train post-SMOTE. A confirmar en branch separado | #12 |

## Naturaleza del dataset

- **Features IoT sintéticas pre-registradas como no informativas.**
  `target_strength = 0.0` en `SYNTHETIC_IOT_PARAMS`. Diseñadas para demo de
  contrato edge, no para mejorar AUC.
- **Dataset de laboratorio.** `churn_curated.csv` es una curaduría del origen
  BankChurners, no el canónico de Kaggle. Clasificación declarada en
  `curation_manifest.json`.
- **Cuarentena MNAR.** Las 131 filas removidas no son MCAR. Prevalencia
  desplazada +0.131 pp, documentado en `curation_manifest.json`.
- **Ruido no determinista por fila.** `rng.normal(0, 1, n)` depende del tamaño
  del lote. `z_ref` es independiente del lote; los valores por fila no.