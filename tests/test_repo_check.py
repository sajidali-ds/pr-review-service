"""scripts/check_repo.py must catch what it promises to, or CI's hygiene job proves nothing."""

import importlib.util
from pathlib import Path

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "check_repo.py"
spec = importlib.util.spec_from_file_location("check_repo", SCRIPT)
check_repo = importlib.util.module_from_spec(spec)
spec.loader.exec_module(check_repo)


def tree(tmp_path: Path, files: dict[str, str]) -> list[str]:
    for name, content in files.items():
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)
    return check_repo.check(tmp_path)


def test_a_clean_tree_has_no_problems(tmp_path):
    assert tree(tmp_path, {"app/a.py": "x = 1\n", "README.md": "hello\n"}) == []


def test_credentials_are_found_in_code_config_and_docs(tmp_path):
    problems = tree(
        tmp_path,
        {
            "app/a.py": 'KEY = "ghp_abcdefghijklmnopqrstuvwxyz0123456789"\n',
            "docker-compose.yml": "  GROQ_API_KEY: gsk_abcdefghijklmnopqrstuvwxyz0123456789\n",
            "docs/notes.md": "postgresql://u:realpassword@db/x\n",
        },
    )
    assert len(problems) == 3 and all("credential" in p for p in problems)


def test_a_pem_key_and_env_files_must_not_be_committed(tmp_path):
    problems = tree(tmp_path, {"secrets/app.pem": "x", ".env": "A=1", "deploy/.env": "A=1"})
    assert len(problems) == 3 and all("must not be committed" in p for p in problems)


def test_the_example_env_file_is_allowed(tmp_path):
    assert tree(tmp_path, {".env.example": "GROQ_API_KEY=\n"}) == []


def test_fake_credentials_in_tests_and_eval_cases_are_not_flagged(tmp_path):
    fake = 'KEY = "ghp_abcdefghijklmnopqrstuvwxyz0123456789"\n'
    assert tree(tmp_path, {"tests/t.py": fake, "evals/cases/x/code.py": fake}) == []


def test_a_line_can_opt_out(tmp_path):
    line = 'KEY = "ghp_abcdefghijklmnopqrstuvwxyz0123456789"  # hygiene: allow\n'
    assert tree(tmp_path, {"app/a.py": line}) == []


def test_markers_and_prints_are_flagged_in_application_code_only(tmp_path):
    problems = tree(
        tmp_path,
        {
            "app/a.py": "# TODO: later\nprint('debug')\nlogger.info('ok')\n",
            "scripts/s.py": "print('a cli may print')\n# FIXME\n",
            "tests/t.py": "# TODO here is fine\nprint('x')\n",
        },
    )
    assert sorted(problems) == [
        "app/a.py:1: leftover marker: # TODO: later",
        "app/a.py:2: print() in application code",
        "scripts/s.py:2: leftover marker: # FIXME",
    ]


def test_the_real_repository_is_clean():
    assert check_repo.check(SCRIPT.parent.parent) == []


def test_placeholders_are_reported_and_only_fail_in_strict_mode(tmp_path, capsys, monkeypatch):
    (tmp_path / "README.md").write_text("# T\nWhat I learned: [FILL IN: yours]\n")
    for argv, expected_exit in (
        (["check_repo", str(tmp_path)], 0),
        (["check_repo", str(tmp_path), "--strict"], 1),
    ):
        monkeypatch.setattr("sys.argv", argv)
        try:
            check_repo.main()
            code = 0
        except SystemExit as exit_:
            code = exit_.code
        assert code == expected_exit
    assert "1 placeholder(s) still to fill in: README.md" in capsys.readouterr().out
    assert check_repo.placeholders(tmp_path) == ["README.md:2"]


def test_gitignored_local_env_file_is_not_treated_as_committed(tmp_path):
    (tmp_path / ".gitignore").write_text(".env\nsecrets/\n*.pem\n")
    (tmp_path / ".env").write_text("A=local-only\n")
    (tmp_path / "deploy").mkdir()
    (tmp_path / "deploy" / ".env").write_text("B=local-only\n")
    assert check_repo.check(tmp_path) == []
