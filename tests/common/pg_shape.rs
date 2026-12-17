//! Shape helpers for the `property_graph` contract, shared by
//! `tests/property_graph_contract.rs` and `tests/entity_typing.rs`.

use serde_json::Value;
use std::collections::BTreeSet;

/// Every path to a value with its JSON type (`/entities/[]/id: string`). Array items
/// share one path, so the shape does not depend on how many facts there are; keys under
/// `properties` are data, not shape.
pub fn shape(v: &Value, path: &str, out: &mut BTreeSet<String>) {
    let ty = match v {
        Value::Null => "null",
        Value::Bool(_) => "boolean",
        Value::Number(_) => "number",
        Value::String(_) => "string",
        Value::Array(_) => "array",
        Value::Object(_) => "object",
    };
    out.insert(format!("{path}: {ty}"));
    match v {
        Value::Array(a) => a.iter().for_each(|x| shape(x, &format!("{path}/[]"), out)),
        Value::Object(m)
            if path.ends_with("/properties") || path.ends_with("/auto_ontology_mcp/columns") =>
        {
            for x in m.values() {
                shape(x, &format!("{path}/*"), out);
            }
        }
        Value::Object(m) => {
            for (k, x) in m {
                shape(x, &format!("{path}/{k}"), out);
            }
        }
        _ => {}
    }
}

pub fn shape_of(v: &Value) -> BTreeSet<String> {
    let mut s = BTreeSet::new();
    shape(v, "", &mut s);
    s
}
