//! Schema-parity harness tests: the Rust port's JSON outputs must match the
//! Python reference outputs' structure (key sets + type tags) against the
//! golden fixtures in `fixtures/`.

use rsi_parity::{assert_schema_match, load_fixture};
use serde_json::json;

#[test]
fn identical_objects_pass() {
    let a = json!({"a": 1, "b": "x"});
    let b = json!({"a": 1, "b": "x"});
    assert!(assert_schema_match(&a, &b).is_ok());
}

#[test]
fn missing_key_fails() {
    let golden = json!({"a": 1, "b": 2});
    let got = json!({"b": 2});
    let err = assert_schema_match(&got, &golden).unwrap_err();
    assert!(
        err.contains('a'),
        "error should name missing key 'a': {err}"
    );
}

#[test]
fn extra_key_fails() {
    let golden = json!({"b": 2});
    let got = json!({"a": 1, "b": 2});
    assert!(assert_schema_match(&got, &golden).is_err());
}

#[test]
fn type_mismatch_fails() {
    let golden = json!({"a": 1});
    let got = json!({"a": "1"});
    assert!(assert_schema_match(&got, &golden).is_err());
}

#[test]
fn int_float_number_ok() {
    let golden = json!({"a": 1.0});
    let got = json!({"a": 1});
    assert!(assert_schema_match(&got, &golden).is_ok());
}

#[test]
fn nested_path_reported() {
    let golden = json!({"gpu_lock": {"holder": "controller-1"}});
    let got = json!({"gpu_lock": {"holder": {"pid": 42}}});
    let err = assert_schema_match(&got, &golden).unwrap_err();
    assert!(
        err.contains("gpu_lock.holder"),
        "error should carry dotted path: {err}"
    );
}

#[test]
fn array_length_and_prototype() {
    let golden = json!([{"x": 1}, {"x": 2}]);
    // Wrong length -> Err
    let too_short = json!([{"x": 9}]);
    assert!(assert_schema_match(&too_short, &golden).is_err());
    // Right length, every element matches prototype golden[0] -> Ok
    let ok = json!([{"x": 3}, {"x": 4}]);
    assert!(assert_schema_match(&ok, &golden).is_ok());
    // Right length, but an element deviates from the prototype -> Err
    let deviant = json!([{"x": 3}, {"y": 4}]);
    assert!(assert_schema_match(&deviant, &golden).is_err());
    // Empty golden array: length equality only, no prototype check
    let empty_golden = json!([]);
    assert!(assert_schema_match(&json!([]), &empty_golden).is_ok());
    assert!(assert_schema_match(&json!([1, "two", null]), &empty_golden).is_err());
}

#[test]
fn golden_files_load() {
    let board = load_fixture("board_golden.json");
    assert!(board.is_object());
    assert_eq!(board.as_object().unwrap().len(), 35);

    let doctor = load_fixture("doctor_golden.json");
    assert!(doctor.is_object());
    assert_eq!(doctor.as_object().unwrap().len(), 14);
}
