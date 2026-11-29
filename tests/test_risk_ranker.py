from app.services.diff_parser import parse_diff
from app.services.risk_ranker import rank_files, score_file
from tests import sample_diffs as d


def file(path: str, line_text: str = "x = 1"):
    return parse_diff(d.added_file(path, 3, line_text))[0]


def test_risky_paths_rank_above_ordinary_code_and_docs():
    files = [
        file("docs/guide.md"),
        file("app/utils.py"),
        file("app/payments/refund.py"),
        file("app/auth/login.py"),
        file("tests/test_utils.py"),
    ]
    order = [r.file.path for r in rank_files(files)]
    assert order[:2] == ["app/auth/login.py", "app/payments/refund.py"]
    assert order.index("app/utils.py") < order.index("tests/test_utils.py")
    assert order[-1] == "docs/guide.md"


def test_config_and_sql_files_get_priority():
    assert score_file(file("db/migrations/001.sql")).score > score_file(file("app/utils.py")).score
    assert score_file(file("config/settings.py")).score > score_file(file("app/utils.py")).score
    assert score_file(file(".github/workflows/ci.yml")).score > 0


def test_dangerous_content_raises_the_score():
    plain = score_file(file("app/utils.py"))
    risky = score_file(file("app/utils.py", "subprocess.run(cmd, shell=True)"))
    assert risky.score > plain.score
    assert any("shell" in reason for reason in risky.reasons)


def test_sql_in_added_lines_is_detected():
    ranked = score_file(file("app/utils.py", 'q = "SELECT * FROM users WHERE id = " + uid'))
    assert any("SQL" in reason for reason in ranked.reasons)


def test_content_rule_counts_once_per_file_not_per_line():
    once = score_file(file("app/utils.py", "eval(x)"))
    assert once.reasons.count("dynamic code execution (+20)") == 1


def test_author_is_not_treated_as_auth_but_authorization_is():
    assert not any("auth" in r for r in score_file(file("AUTHORS.md")).reasons)
    assert "auth/security path (+30)" in score_file(file("app/authorization.py")).reasons


def test_ties_are_ordered_by_path_for_determinism():
    ranked = rank_files([file("b/x.py"), file("a/x.py")])
    assert [r.file.path for r in ranked] == ["a/x.py", "b/x.py"]
