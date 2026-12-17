//! How table and column names become entity types, relation names and row names: the
//! naming rules every table reader shares (SQLite, SQL dumps, CSV and nested documents),
//! with no dependencies so the engine builds them with or without its document readers.

/// Singular, lower-case form of an English plural (`categories` -> `category`).
pub fn singularize(word: &str) -> String {
    let w = word.to_ascii_lowercase();
    match w.as_str() {
        "people" => return "person".to_string(),
        "children" => return "child".to_string(),
        "men" => return "man".to_string(),
        "women" => return "woman".to_string(),
        "status" | "news" | "series" | "species" | "analysis" => return w,
        _ => {}
    }
    if w.len() > 4 && w.ends_with("ies") {
        format!("{}y", &w[..w.len() - 3])
    } else if w.len() > 4
        && (w.ends_with("ches")
            || w.ends_with("shes")
            || w.ends_with("xes")
            || w.ends_with("zes")
            || w.ends_with("sses"))
    {
        w[..w.len() - 2].to_string()
    } else if w.len() > 2 && w.ends_with('s') && !w.ends_with("ss") && !w.ends_with("us") {
        w[..w.len() - 1].to_string()
    } else {
        w
    }
}

/// `order_items` -> `OrderItem`, `customers` -> `Customer`.
pub fn table_entity_type(table: &str) -> String {
    let parts: Vec<&str> = table
        .split(|c: char| !c.is_alphanumeric())
        .filter(|p| !p.is_empty())
        .collect();
    if parts.is_empty() {
        return "Record".to_string();
    }
    let last = parts.len() - 1;
    let mut out = String::new();
    for (i, p) in parts.iter().enumerate() {
        let word = if i == last {
            singularize(p)
        } else {
            p.to_ascii_lowercase()
        };
        let mut chars = word.chars();
        if let Some(first) = chars.next() {
            out.extend(first.to_uppercase());
            out.push_str(chars.as_str());
        }
    }
    out
}

/// `customer_id` -> `HAS_CUSTOMER`, `author_id` -> `HAS_AUTHOR`, `org` -> `ORG`.
pub fn fk_relation_name(fk_col: &str, target_table: &str) -> String {
    let lower = fk_col.to_ascii_lowercase();
    let stem = lower
        .strip_suffix("_id")
        .or_else(|| lower.strip_suffix("id").filter(|s| s.len() >= 3))
        .unwrap_or(&lower);
    let base = if stem.is_empty() || stem == "id" {
        singularize(target_table)
    } else {
        stem.to_string()
    };
    let clean: String = base
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() {
                c.to_ascii_uppercase()
            } else {
                '_'
            }
        })
        .collect();
    let clean = clean.trim_matches('_');
    if clean.is_empty() {
        "REFERENCES".to_string()
    } else {
        format!("HAS_{clean}")
    }
}

/// Column names that hold a row's display name, best first.
pub const ROW_NAME_COLUMNS: &[&str] = &[
    "name",
    "full_name",
    "fullname",
    "title",
    "label",
    "display_name",
    "username",
    "email",
    "slug",
    "code",
    "sku",
];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn table_names_become_singular_types() {
        assert_eq!(table_entity_type("order_items"), "OrderItem");
        assert_eq!(table_entity_type("categories"), "Category");
        assert_eq!(table_entity_type("people"), "Person");
        assert_eq!(table_entity_type("--"), "Record");
    }

    #[test]
    fn foreign_keys_become_has_relations() {
        assert_eq!(fk_relation_name("customer_id", "customers"), "HAS_CUSTOMER");
        assert_eq!(fk_relation_name("id", "authors"), "HAS_AUTHOR");
        assert_eq!(fk_relation_name("org", "orgs"), "HAS_ORG");
    }

    #[test]
    fn plurals_singularize() {
        assert_eq!(singularize("Boxes"), "box");
        assert_eq!(singularize("status"), "status");
        assert_eq!(singularize("class"), "class");
        assert_eq!(singularize("children"), "child");
    }
}
