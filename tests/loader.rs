//! Loader validation.

use egraph_tw_extraction::{EGraph, EGraphBuilder, Error};

fn load(json: &str) -> Result<EGraph, Error> {
    EGraph::from_json_str(json)
}

#[test]
fn negative_cost_is_rejected() {
    let err =
        load(r#"{"nodes": {"a": {"op": "a", "eclass": "A", "cost": -1}}, "root_eclasses": ["A"]}"#)
            .unwrap_err();
    assert!(matches!(&err, Error::InvalidCost { node, cost } if node == "a" && *cost == -1.0));
    assert!(err.to_string().contains("non-negative"));
}

#[test]
fn non_finite_costs_are_rejected() {
    for cost in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let mut b = EGraphBuilder::new();
        b.add_node("a", "a", "A", cost, Vec::<String>::new())
            .add_root("A");
        assert!(
            matches!(b.build(), Err(Error::InvalidCost { .. })),
            "{cost}"
        );
    }
    // JSON has no NaN literal and out-of-range numbers are not accepted either.
    assert!(matches!(
        load(
            r#"{"nodes": {"a": {"op": "a", "eclass": "A", "cost": NaN}}, "root_eclasses": ["A"]}"#
        ),
        Err(Error::Json(_))
    ));
}

#[test]
fn zero_and_integer_costs_are_accepted() {
    let eg = load(
        r#"{"nodes": {"a": {"op": "a", "eclass": "A", "cost": 0},
                      "b": {"op": "b", "eclass": "A", "cost": 7}}, "root_eclasses": ["A"]}"#,
    )
    .unwrap();
    assert_eq!(eg.node(eg.find_node("a").unwrap()).cost(), 0.0);
    assert_eq!(eg.node(eg.find_node("b").unwrap()).cost(), 7.0);
}

#[test]
fn missing_fields_use_egraph_serialize_defaults() {
    // `children` defaults to empty and `cost` to 1.
    let eg =
        load(r#"{"nodes": {"a": {"op": "a", "eclass": "A"}}, "root_eclasses": ["A"]}"#).unwrap();
    let a = eg.node(eg.find_node("a").unwrap());
    assert!(a.children().is_empty());
    assert_eq!(a.cost(), 1.0);
}

#[test]
fn unknown_child_is_rejected() {
    let err = load(
        r#"{"nodes": {"a": {"op": "a", "children": ["zz"], "eclass": "A"}}, "root_eclasses": ["A"]}"#,
    )
    .unwrap_err();
    assert!(matches!(err, Error::UnknownChild { node, child } if node == "a" && child == "zz"));
}

#[test]
fn unknown_root_is_rejected() {
    let err = load(r#"{"nodes": {"a": {"op": "a", "eclass": "A"}}, "root_eclasses": ["B"]}"#)
        .unwrap_err();
    assert!(matches!(err, Error::UnknownRootClass(r) if r == "B"));
}

#[test]
fn no_roots_is_rejected() {
    assert!(matches!(
        load(r#"{"nodes": {"a": {"op": "a", "eclass": "A"}}}"#),
        Err(Error::NoRoots)
    ));
    assert!(matches!(
        load(r#"{"nodes": {"a": {"op": "a", "eclass": "A"}}, "root_eclasses": []}"#),
        Err(Error::NoRoots)
    ));
}

#[test]
fn duplicate_roots_are_merged() {
    let eg = load(
        r#"{"nodes": {"a": {"op": "a", "eclass": "A"}, "b": {"op": "b", "eclass": "B"}},
            "root_eclasses": ["B", "A", "B"]}"#,
    )
    .unwrap();
    let ids: Vec<&str> = eg.roots().iter().map(|&r| eg.class_id(r)).collect();
    assert_eq!(ids, ["B", "A"]);
}

#[test]
fn duplicate_node_in_builder_is_rejected() {
    let mut b = EGraphBuilder::new();
    b.add_node("a", "a", "A", 1.0, Vec::<String>::new());
    b.add_node("a", "b", "A", 1.0, Vec::<String>::new());
    b.add_root("A");
    assert!(matches!(b.build(), Err(Error::DuplicateNode(id)) if id == "a"));
}

#[test]
fn malformed_json_is_rejected() {
    assert!(matches!(load("{"), Err(Error::Json(_))));
    assert!(matches!(load(r#"{"nodes": []}"#), Err(Error::Json(_))));
    assert!(matches!(
        load(r#"{"nodes": {"a": {"op": "a"}}, "root_eclasses": ["A"]}"#),
        Err(Error::Json(_))
    ));
}

#[test]
fn extra_fields_are_ignored() {
    let eg = load(
        r#"{"nodes": {"a": {"op": "a", "eclass": "A", "subsumed": false}},
            "root_eclasses": ["A"], "class_data": {"A": {"type": "T"}}, "comment": "x"}"#,
    )
    .unwrap();
    assert_eq!(eg.num_nodes(), 1);
}

#[test]
fn missing_file_is_an_io_error() {
    assert!(matches!(
        EGraph::from_path("/nonexistent/egraph.json"),
        Err(Error::Io(_))
    ));
}

#[test]
fn builder_builds_an_egraph() {
    let mut b = EGraphBuilder::new();
    b.add_node("x", "x", "X", 1.0, Vec::<String>::new());
    b.add_node("f", "f", "F", 2.0, ["x", "x"]);
    b.add_root("F");
    let egraph = b.build().unwrap();
    assert_eq!(egraph.num_classes(), 2);
}
