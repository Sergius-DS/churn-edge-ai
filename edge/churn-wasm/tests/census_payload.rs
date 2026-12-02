//! CENSO B2 — payload. Fija el comportamiento ACTUAL, no el deseado.
//!
//! GAP DECLARADO: preprocessing.rs:40 `_ => contract.numeric_imputer.values[i]`
//! colapsa tres estados en uno. Ausente, null, string, bool, array y objeto
//! reciben todos la media del imputer. `invalid ≠ missing` no se cumple.
//! La rama de la línea 39 (`Number::as_f64().unwrap_or`) es muerta:
//! sin `arbitrary_precision`, as_f64 es total. La red está donde no hay caída.
//!
//! AL CERRAR C: el segundo test se invierte — string donde se espera número
//! debe producir Err, no la media.
//!
//! HISTORIAL:
//! - fe8e996 (censo B2): preprocessing.rs:40 `_ => imputer.values[i]` colapsaba
//!   ausencia, null y tipo inválido. `{}` y `{"campo": "9999"}` producían Ok.
//!   La rama Number::as_f64().unwrap_or era muerta (sin arbitrary_precision).
//!
//! - C4 (este commit): match separa Number (usar) de None|Null (imputar) de
//!   otros tipos (Err). El primer test se conserva: `{}` sigue siendo Ok
//!   (ausencia total legítima). El segundo se invierte: string → Err.
//!   Se agrega un tercer test positivo: `null` → Ok (ausencia explícita ≠ invalid).
//!
//! - C5 (este commit): mismo patrón que C4 aplicado a payload categórico.
//!   El match `_ => imputer` colapsaba ausencia, null y tipo inválido.
//!   Ahora String (usar), None|Null (imputar), otros tipos (Err con "C5:").
//!   Se agregan dos tests: rechazo de number en campo string, y control
//!   positivo de null categórico (simetría con census_null_is_treated_as_absence).

use churn_wasm::contract::InferenceContract;
use churn_wasm::preprocessing::preprocess;
use serde_json::json;

const LIVE: &str = include_str!("../../inference_contract_edge_iot.json");

fn live() -> InferenceContract {
    InferenceContract::from_json(LIVE).expect("contrato vivo debe parsear")
}

/// Ausencia total de payload: caso límite legítimo.
/// La ausencia de claves debe seguir produciendo un cliente imputado completo.
/// Este test NO se invierte en C4: `{}` sigue siendo Ok.
#[test]
fn census_empty_payload_is_imputed_from_training_means() {
    let c = live();
    let r = preprocess(&json!({}), &c);
    assert!(r.is_ok(),
        "{{}} debe seguir siendo Ok: la ausencia total de payload es legítima");
}

/// Invalid ≠ missing: un string donde se espera un número debe rechazarse.
/// En B2 este test pasaba porque el `_` del match imputaba cualquier tipo.
/// En C4 se invierte: el preprocessing debe fallar con mensaje etiquetado "C4:".
///
/// Usamos `.is_err()` + `.err().unwrap()` en lugar de `expect_err()` para no
/// exigir `Debug` sobre `PreprocessedInput`. Cero contaminación de producción.
/// Patrón consistente con census_contract_schema.rs y census_base_score.rs.
#[test]
fn census_string_where_number_expected_is_rejected() {
    let c = live();
    let r = preprocess(&json!({ "Total_Trans_Ct": "9999" }), &c);
    assert!(r.is_err(),
        "C4: string en campo numérico debe rechazarse");
    let err = r.err().unwrap();
    assert!(err.contains("C4:"),
        "el rechazo debe venir de la validación de tipo en preprocess: {err}");
    assert!(err.contains("Total_Trans_Ct"),
        "el error debe nombrar el campo que falló: {err}");
    assert!(err.contains("String"),
        "el error debe nombrar el tipo recibido: {err}");
}

/// Ausencia explícita: `null` es semánticamente ausencia, no tipo inválido.
/// Control positivo de C4: un futuro "endurecimiento" erróneo no debe convertir
/// `null` en Err. La frontera `invalid ≠ missing` se defiende desde ambos lados.
#[test]
fn census_null_is_treated_as_absence() {
    let c = live();
    let r = preprocess(&json!({ "Total_Trans_Ct": null }), &c);
    assert!(r.is_ok(),
        "null es ausencia explícita: debe imputarse, no rechazarse");
}

/// C5: invalid ≠ missing en categóricos.
/// `{"Gender": 42}` (number donde se espera string) debe rechazarse.
/// Antes de C5, caía en `_` y se imputaba a la moda silenciosamente.
#[test]
fn census_number_where_string_expected_is_rejected() {
    let c = live();
    let r = preprocess(&json!({ "Gender": 42 }), &c);
    assert!(r.is_err(),
        "C5: number en campo categórico debe rechazarse");
    let err = r.err().unwrap();
    assert!(err.contains("C5:"),
        "el rechazo debe venir de la validación categórica: {err}");
    assert!(err.contains("Gender"),
        "el error debe nombrar el campo que falló: {err}");
    assert!(err.contains("Number"),
        "el error debe nombrar el tipo recibido: {err}");
}

/// C5: ausencia explícita en categórico sigue imputándose.
/// Control positivo simétrico a `census_null_is_treated_as_absence` (numérico).
/// La frontera `invalid ≠ missing` se defiende en ambos tipos.
#[test]
fn census_null_is_treated_as_absence_in_categorical() {
    let c = live();
    let r = preprocess(&json!({ "Gender": null }), &c);
    assert!(r.is_ok(),
        "null en categórico es ausencia explícita: debe imputarse");
}