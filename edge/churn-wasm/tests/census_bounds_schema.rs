// edge/churn-wasm/tests/census_bounds_schema.rs
//! CENSO B3 — forma de los bounds.
//!
//! HISTORIAL:
//! - fe8e996 (censo B3): iot_bounds era HashMap<String, Vec<f64>>. El
//!   comentario decía "arrays [lo, hi] de 2 elementos"; nada lo enforced.
//!   Aceptaba [], [100,0] y [1,2,3] por igual. El clamping llegaba a
//!   f64::clamp(100, 0) — UB o pánico según el caso.
//!
//! - C2 (este commit): iot_bounds es HashMap<String, [f64; 2]>. Serde
//!   rechaza longitud ≠ 2 en el parse; from_json valida lo ≤ hi finitos.
//!   Los 3 tests se invierten. La capa que rechaza se distingue por el
//!   PREFIJO del error (estable, no depende del texto de serde_json):
//!     "Error parseando contrato:" → serde rechazó el parse
//!     "C2:"                       → from_json rechazó la invariante
//!   No dependemos de "invalid length" porque serde_json emite
//!   "trailing characters" para [1,2,3] (lee 2, choca con la coma del 3°).

use churn_wasm::contract::InferenceContract;

const LIVE: &str = include_str!("../../inference_contract_edge_iot.json");

fn with_bound(bound: serde_json::Value) -> Result<InferenceContract, String> {
    let mut v: serde_json::Value = serde_json::from_str(LIVE).unwrap();
    v["iot_bounds"]["app_open_count_30d"] = bound;
    InferenceContract::from_json(&v.to_string())
}

/// C2: `[]` rechazado por serde al deserializar `[f64; 2]`.
#[test]
fn census_empty_bound_is_rejected() {
    let err = with_bound(serde_json::json!([]))
        .expect_err("C2: [] debe rechazarse en el parse de serde");
    assert!(
        err.starts_with("Error parseando contrato:"),
        "el rechazo debe venir de serde (parse), no de la invariante: {err}"
    );
}

/// C2: `[100, 0]` deserializa (longitud correcta) pero from_json rechaza
/// por invariante lo ≤ hi. Esta capa es independiente de serde — si
/// alguien revierte el tipo a Vec<f64>, este test sigue fallando.
#[test]
fn census_inverted_bound_is_rejected() {
    let err = with_bound(serde_json::json!([100.0, 0.0]))
        .expect_err("C2: [100,0] debe rechazarse por invariante lo<=hi");
    assert!(
        err.starts_with("C2:"),
        "el rechazo debe venir de from_json (invariante), no de serde: {err}"
    );
}

/// C2: `[1, 2, 3]` rechazado por serde. Mismo mecanismo que `[]`,
/// distinta longitud — el chequeo no es "solo el caso vacío".
///
/// Nota: serde_json reporta "trailing characters" (no "invalid length")
/// porque `deserialize_tuple` lee 2 elementos y el `end()` choca con
/// la coma del tercero. Ambos son mensajes de serde; asertamos sobre el
/// prefijo, no sobre el texto exacto.
#[test]
fn census_oversized_bound_is_rejected() {
    let err = with_bound(serde_json::json!([1.0, 2.0, 3.0]))
        .expect_err("C2: [1,2,3] debe rechazarse en el parse de serde");
    assert!(
        err.starts_with("Error parseando contrato:"),
        "el rechazo debe venir de serde (parse), no de la invariante: {err}"
    );
}