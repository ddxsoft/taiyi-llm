const FORBIDDEN: &[&str] = &[
    "api_key",
    "secret",
    "bearer ",
    "x-api-key",
    "x-goog-api-key",
    "credential",
    "account",
    "billing",
];

#[test]
fn catalog_fixtures_do_not_contain_secret_or_account_terms() {
    let fixtures = [
        include_str!("../../../examples/catalog/openai_compatible.json"),
        include_str!("../../../examples/catalog/openai_responses.json"),
        include_str!("../../../examples/catalog/anthropic.json"),
        include_str!("../../../examples/catalog/gemini.json"),
        include_str!("../../../examples/catalog/ollama_static.json"),
    ];

    for fixture in fixtures {
        let lower = fixture.to_ascii_lowercase();
        for forbidden in FORBIDDEN {
            assert!(
                !lower.contains(forbidden),
                "catalog fixture contains forbidden term: {forbidden}"
            );
        }
    }
}
