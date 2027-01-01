from scripts.check_policy import check_rules, private_path


def test_private_path_even_if_force_added():
    for path in [
        "docs/internal/mock.json",
        "web/.env.local",
        "data/generated/data.csv",
        "key.PEM",
        "data/raw/movies.csv",
        "data/movies.json",
        "artifacts/models/model.joblib",
        "keys/service.private",
        "secrets/token.json",
        "web/data/snapshot.json",
    ]:
        assert private_path(path)
    for path in [
        "data/ip_rules.yml",
        "data/README.md",
        "web/.env.example",
        "docs/forward.md",
        "tests/forecast_fixture.py",
    ]:
        assert not private_path(path)


def test_reference_must_resolve_to_a_definition(tmp_path):
    path = tmp_path / "example.py"
    path.write_text("def guard(): pass\n")
    policy = (
        f"## Enforced Rules\n| Rule | Enforced by |\n| --- | --- |\n| Gate | `{path}::guard` |\n"
    )
    assert check_rules(policy, set())
    assert not check_rules(policy, {str(path)})
    path.write_text("def old_guard(): pass\n# guard\n")
    assert check_rules(policy, {str(path)})
