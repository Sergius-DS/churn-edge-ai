# CASE STUDY — churn-edge-ai

**Tag:** v1.0-audit

## Afirmación inicial

Al cierre de Fase 3: paridad Python ↔ Rust certificada (diff 1.81e-11), AUC 0.9925,
23 tests pasando. El proyecto declaraba "cadena de custodia SSOT de punta a punta".

## Hallazgo

La afirmación era falsa en un tramo: los artefactos de inferencia publicados
(`edge/inference_contract_edge_iot.json`) tenían `numeric_imputer.values` en
unidades ×1000, producto del bug de locale del origen. Ningún test lo detectaba
porque el motor WASM era estricto **sobre artefactos contaminados**: la paridad
certificaba la coincidencia motor↔artefacto, no la corrección artefacto↔realidad.

**Cinco caminos silentes** donde el fallo era indistinguible del éxito:

| # | Camino | Comportamiento previo | Corrección |
|---|---|---|---|
| C1 | `base_score` XGBoost 2.x (`"[5E-1]"`) | Parseo fallaba, fallback `0.5`. Coincidía con `logit(0.5)=0` → paridad verde por coincidencia | `parse_base_score_as_margin()` sin fallback, valida `(0,1)`, retorna logit |
| C3 | `#[serde(default)]` en controles IoT | Contrato sin firewall/bounds/consent cargaba con `firewall=[]`, `consent=false` | Eliminados los 4 defaults; `missing field` en el parse |
| C2 | `iot_bounds: Vec<f64>` | `[]`, `[100,0]`, `[1,2,3]` aceptados. `clamp(100,0)` = UB/pánico | `[f64;2]` + invariante `lo ≤ hi` finitos en `from_json` |
| C4 | Colapso `invalid ≠ missing` en payload numérico | `"9999"` (string) se imputaba como ausencia. `{}` y `{"campo": "9999"}` producían `Ok` | Match 3 brazos: `Number` usar, `None\|Null` imputar, otros `Err` con prefijo `"C4:"` |
| C5 | Colapso `invalid ≠ missing` en payload categórico | `{"Gender": 42}` se imputaba a la moda. Mismo patrón que C4 | Match 3 brazos con prefijo `"C5:"` |

Además, la corrección SSOT del origen mutado: parse de locale probado contra
identidad algebraica (`utilización = revolvente / límite`), **INV-2 = 100%**
sobre las 10.127 filas. Cuarentena de 131 celdas con **MNAR medido** (z = −3.10,
las fechas caían sobre filas de trend alto, no al azar).

## Método

- **Censo antes de endurecer.** Cada gap tiene un test de caracterización
  (`census_*.rs`) que documenta el comportamiento actual con la convención
  `"si falla, C ya aterrizó"`. La inversión del censo es el diff auditable
  del cierre.
- **Oráculo algebraico.** La reconstrucción de `Avg_Utilization_Ratio` se
  validó contra `round(Total_Revolving_Bal / Credit_Limit, 3)` en las 10.127
  filas. Una regla equivocada no reproduce una identidad diez mil veces.
- **Cuarentena con cadena de custodia.** `curation_manifest.json` con
  `sha256(raw)`, `sha256(script)`, `sha256(contrato)`, composición exacta de
  las 131 filas removidas (123 Existing, 8 Attrited), prevalencia antes/después.
- **Un gap por rama, un merge `--no-ff` por gap.** C1, C3, C2, C4, C5 —
  historia separable, auditable.
- **Regeneración atómica.** Los artefactos de inferencia regenerados con
  `IOT_REFERENCE` canónica (`Total_Trans_Ct: (65.2112, 23.3703)`, no `(140, 58)`).
  Contrato final con `numeric_imputer.values = 0.7058 / 0.7576 / 0.2764`
  (no ×1000).

## Lección transversal

Los dos desvíos de la rama (C2, C4) tuvieron la misma causa raíz:

> Los tests del motor asertan sobre **el contrato del motor**
> (`"C2:"`, `"C4:"`, `"C5:"`), no sobre **el contrato de sus dependencias**
> (`"invalid length"` de `serde_json`, `Debug` bound de `expect_err`).

La regla emergente: **prefijo propio en cada error, aserto sobre el prefijo,
cero acoplamiento al texto de la librería de turno**.

## Estado final (tag v1.0-audit)

| Gate | Resultado |
|---|---|
| Origen mutado rechazado por contrato | 4 violaciones detectadas |
| Cuarentena MNAR | 131 filas, z = −3.10 |
| INV-1 / INV-2 sobre curated | 100% / 100% |
| `IOT_REFERENCE` | medida sobre train, ddof=1, con provenance |
| Contrato de inferencia | unidades canónicas |
| Censos invertidos | C1, C2, C3, C4, C5 |
| Tests WASM | **25/25 verdes** contra artefactos limpios |
| Paridad Python ↔ Rust | verde sobre datos canónicos |

## Límites declarados

Ver `LIMITATIONS.md`. Deudas diferidas: mock bank lookup, `deny_unknown_fields`,
threshold-leakage. Features IoT sintéticas pre-registradas como no informativas.
Dataset de laboratorio.