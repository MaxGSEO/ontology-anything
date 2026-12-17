//! Auto IRI linking: common types get their schema.org IRI from a small built-in table,
//! so JSON-LD and Turtle output joins the shared vocabulary without a model call. A type
//! that already has an `iri` (the user's, or an OWL class) is never changed. Every `iri`
//! says where it came from (`iri_source`: `user` or `builtin`), so a reader can tell a
//! declared mapping from a guess made from the name.

use super::{IriSource, OntologySchema};

const SCHEMA_ORG: &str = "https://schema.org/";

/// Entity type names (folded: lowercase, letters and digits only) -> schema.org class.
const ENTITY_TYPES: &[(&str, &str)] = &[
    ("person", "Person"),
    ("people", "Person"),
    ("human", "Person"),
    ("organization", "Organization"),
    ("organisation", "Organization"),
    ("org", "Organization"),
    ("company", "Organization"),
    ("corporation", "Corporation"),
    ("business", "Organization"),
    ("institution", "Organization"),
    ("educationalorganization", "EducationalOrganization"),
    ("university", "CollegeOrUniversity"),
    ("school", "School"),
    ("governmentorganization", "GovernmentOrganization"),
    ("sportsteam", "SportsTeam"),
    ("place", "Place"),
    ("location", "Place"),
    ("loc", "Place"),
    ("gpe", "Place"),
    ("city", "City"),
    ("country", "Country"),
    ("state", "State"),
    ("address", "PostalAddress"),
    ("event", "Event"),
    ("product", "Product"),
    ("brand", "Brand"),
    ("creativework", "CreativeWork"),
    ("work", "CreativeWork"),
    ("book", "Book"),
    ("article", "Article"),
    ("movie", "Movie"),
    ("film", "Movie"),
    ("musicrecording", "MusicRecording"),
    ("song", "MusicRecording"),
    ("album", "MusicAlbum"),
    ("software", "SoftwareApplication"),
    ("softwareapplication", "SoftwareApplication"),
    ("dataset", "Dataset"),
    ("report", "Report"),
    ("medicalcondition", "MedicalCondition"),
    ("disease", "MedicalCondition"),
    ("drug", "Drug"),
    ("medication", "Drug"),
    ("jobposting", "JobPosting"),
    ("occupation", "Occupation"),
    ("role", "Role"),
    ("offer", "Offer"),
    ("order", "Order"),
    ("invoice", "Invoice"),
    ("language", "Language"),
];

/// Relation type names (folded) -> schema.org property with the same direction.
const RELATION_TYPES: &[(&str, &str)] = &[
    ("worksfor", "worksFor"),
    ("worksat", "worksFor"),
    ("employedby", "worksFor"),
    ("memberof", "memberOf"),
    ("affiliatedwith", "affiliation"),
    ("alumniof", "alumniOf"),
    ("bornin", "birthPlace"),
    ("birthplace", "birthPlace"),
    ("diedin", "deathPlace"),
    ("locatedin", "containedInPlace"),
    ("parentorganization", "parentOrganization"),
    ("subsidiaryof", "parentOrganization"),
    ("spouse", "spouse"),
    ("spouseof", "spouse"),
    ("marriedto", "spouse"),
    ("knows", "knows"),
    ("nationality", "nationality"),
    ("citizenof", "nationality"),
    ("homelocation", "homeLocation"),
    ("livesin", "homeLocation"),
];

fn folded(name: &str) -> String {
    name.chars()
        .filter(char::is_ascii_alphanumeric)
        .map(|c| c.to_ascii_lowercase())
        .collect()
}

/// The schema.org IRI of an entity type name, if the table knows it.
pub fn entity_iri(name: &str) -> Option<String> {
    let f = folded(name);
    ENTITY_TYPES
        .iter()
        .find(|(k, _)| *k == f)
        .map(|(_, v)| format!("{SCHEMA_ORG}{v}"))
}

/// The schema.org IRI of a relation type name, if the table knows it.
pub fn relation_iri(name: &str) -> Option<String> {
    let f = folded(name);
    RELATION_TYPES
        .iter()
        .find(|(k, _)| *k == f)
        .map(|(_, v)| format!("{SCHEMA_ORG}{v}"))
}

/// True when `name` is the schema.org term itself (`Person`), not a synonym (`Human`).
fn is_exact(name: &str, iri: &str) -> bool {
    folded(name) == folded(iri.trim_start_matches(SCHEMA_ORG))
}

/// Fills `iri` on every type that has none and that the table knows. Two types never
/// get the same IRI: the type named exactly like the schema.org term wins, then the
/// first in schema order. An `iri` already there with no `iri_source` is marked `user`,
/// a filled one `builtin`. Returns how many types were linked.
pub fn link_iris(schema: &mut OntologySchema) -> usize {
    for t in &mut schema.entity_types {
        if t.iri.is_some() && t.iri_source.is_none() {
            t.iri_source = Some(IriSource::User);
        }
    }
    for t in &mut schema.relation_types {
        if t.iri.is_some() && t.iri_source.is_none() {
            t.iri_source = Some(IriSource::User);
        }
    }
    let mut n = 0;
    let mut taken: std::collections::HashSet<String> = schema
        .entity_types
        .iter()
        .filter_map(|t| t.iri.clone())
        .chain(schema.relation_types.iter().filter_map(|t| t.iri.clone()))
        .collect();
    for exact in [true, false] {
        for t in schema.entity_types.iter_mut().filter(|t| t.iri.is_none()) {
            if let Some(i) = entity_iri(&t.name).filter(|i| is_exact(&t.name, i) == exact) {
                if taken.insert(i.clone()) {
                    t.iri = Some(i);
                    t.iri_source = Some(IriSource::Builtin);
                    n += 1;
                }
            }
        }
        for t in schema.relation_types.iter_mut().filter(|t| t.iri.is_none()) {
            if let Some(i) = relation_iri(&t.name).filter(|i| is_exact(&t.name, i) == exact) {
                if taken.insert(i.clone()) {
                    t.iri = Some(i);
                    t.iri_source = Some(IriSource::Builtin);
                    n += 1;
                }
            }
        }
    }
    if n > 0 {
        tracing::debug!(linked = n, "schema.org IRIs linked");
    }
    n
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::schema::{EntityTypeDef, RelationTypeDef};

    fn et(name: &str, iri: Option<&str>) -> EntityTypeDef {
        EntityTypeDef {
            name: name.into(),
            description: None,
            properties: Default::default(),
            keys: vec![],
            synonyms: vec![],
            iri: iri.map(str::to_string),
            iri_source: None,
            same_as: vec![],
            subclass_of: None,
            disjoint_with: Vec::new(),
            partition_key: Vec::new(),
            implied_name: false,
            related_synonyms: Vec::new(),
            broad_synonyms: Vec::new(),
            narrow_synonyms: Vec::new(),
            label: None,
        }
    }

    #[test]
    fn links_common_types_and_never_overrides() {
        let mut s = OntologySchema::default();
        s.entity_types = vec![
            et("Person", None),
            et("organization", None),
            et("Location", None),
            et("Widget", None),
            et("Company", Some("https://example.org/Firm")),
        ];
        s.relation_types = vec![RelationTypeDef {
            aliases: Vec::new(),
            roles: Default::default(),
            name: "WORKS_FOR".into(),
            description: None,
            source: "Person".into(),
            target: "organization".into(),
            properties: Default::default(),
            cardinality: None,
            iri: None,
            iri_source: None,
            same_as: vec![],
            subclass_of: None,
            disjoint_with: Vec::new(),
            key_columns: Vec::new(),
            key_name: None,
            label: None,
            separator: None,
        }];
        assert_eq!(link_iris(&mut s), 4);
        let iri = |i: usize| s.entity_types[i].iri.clone();
        assert_eq!(iri(0).as_deref(), Some("https://schema.org/Person"));
        assert_eq!(iri(1).as_deref(), Some("https://schema.org/Organization"));
        assert_eq!(iri(2).as_deref(), Some("https://schema.org/Place"));
        assert_eq!(iri(3), None);
        assert_eq!(iri(4).as_deref(), Some("https://example.org/Firm"));
        let src = |i: usize| s.entity_types[i].iri_source;
        assert_eq!(src(0), Some(IriSource::Builtin));
        assert_eq!(src(3), None);
        assert_eq!(src(4), Some(IriSource::User));
        assert_eq!(s.relation_types[0].iri_source, Some(IriSource::Builtin));
        assert_eq!(
            s.relation_types[0].iri.as_deref(),
            Some("https://schema.org/worksFor")
        );
    }

    #[test]
    fn two_types_never_share_an_iri() {
        let mut s = OntologySchema::default();
        s.entity_types = vec![et("Company", None), et("Organization", None)];
        link_iris(&mut s);
        assert_eq!(
            s.entity_types[0].iri, None,
            "Company yields to the exact term"
        );
        assert_eq!(
            s.entity_types[1].iri.as_deref(),
            Some("https://schema.org/Organization")
        );
    }
}
