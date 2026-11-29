"""Hand-written sample diffs. Built from lists of lines so trailing spaces survive editors."""


def _diff(*lines: str) -> str:
    return "\n".join(lines) + "\n"


# Two hunks. Blank context line is a single space, exactly as git prints it.
MODIFIED = _diff(
    "diff --git a/app/auth.py b/app/auth.py",
    "index 83db48f..bf2a3c1 100644",
    "--- a/app/auth.py",
    "+++ b/app/auth.py",
    "@@ -10,7 +10,8 @@ def login(user):",
    "     token = make_token(user)",
    "     if not token:",
    "         return None",
    "-    save(token)",
    "+    password = user.password",
    "+    save(token, password)",
    "     return token",
    " ",
    " def logout(user):",
    "@@ -40,3 +41,4 @@ def helper():",
    "     a = 1",
    "     b = 2",
    "     return a + b",
    "+# end",
)

RENAMED_WITH_EDIT = _diff(
    "diff --git a/old_name.py b/new_name.py",
    "similarity index 90%",
    "rename from old_name.py",
    "rename to new_name.py",
    "index 1111111..2222222 100644",
    "--- a/old_name.py",
    "+++ b/new_name.py",
    "@@ -1,3 +1,3 @@",
    " import os",
    "-x = 1",
    "+x = 2",
    " y = 3",
)

PURE_RENAME = _diff(
    "diff --git a/a.py b/b.py",
    "similarity index 100%",
    "rename from a.py",
    "rename to b.py",
)

DELETED = _diff(
    "diff --git a/old.py b/old.py",
    "deleted file mode 100644",
    "index 3333333..0000000",
    "--- a/old.py",
    "+++ /dev/null",
    "@@ -1,2 +0,0 @@",
    '-print("a")',
    '-print("b")',
)

ADDED = _diff(
    "diff --git a/new.py b/new.py",
    "new file mode 100644",
    "index 0000000..4444444",
    "--- /dev/null",
    "+++ b/new.py",
    "@@ -0,0 +1,2 @@",
    "+def f():",
    "+    return 1",
)

BINARY = _diff(
    "diff --git a/logo.png b/logo.png",
    "new file mode 100644",
    "index 0000000..5555555",
    "Binary files /dev/null and b/logo.png differ",
)

NO_NEWLINE = _diff(
    "diff --git a/n.txt b/n.txt",
    "index 1111111..2222222 100644",
    "--- a/n.txt",
    "+++ b/n.txt",
    "@@ -1,2 +1,2 @@",
    " keep",
    "-old",
    "\\ No newline at end of file",
    "+new",
    "\\ No newline at end of file",
)

# A removed line "-- old comment" shows up as "--- old comment": it must not be read as a header.
DASH_CONTENT = _diff(
    "diff --git a/q.sql b/q.sql",
    "index 1111111..2222222 100644",
    "--- a/q.sql",
    "+++ b/q.sql",
    "@@ -1,3 +1,3 @@",
    " select 1;",
    "--- old comment",
    "+-- new comment",
    " select 2;",
)

# Pure insertion in the middle of a file: old count is 0, so old_start is the line BEFORE.
PURE_INSERT = _diff(
    "diff --git a/m.py b/m.py",
    "index 1111111..2222222 100644",
    "--- a/m.py",
    "+++ b/m.py",
    "@@ -5,0 +6,2 @@ def m():",
    "+a = 1",
    "+b = 2",
)

# Count omitted in the header means 1.
SINGLE_LINE = _diff(
    "diff --git a/s.py b/s.py",
    "index 1111111..2222222 100644",
    "--- a/s.py",
    "+++ b/s.py",
    "@@ -3 +3 @@",
    "-a",
    "+b",
)


def added_file(path: str, n_lines: int, line_text: str = 'value = "x" * 10') -> str:
    """A new file with n_lines added lines: handy for big-hunk and big-file tests."""
    body = [f"+{line_text}  # {i}" for i in range(1, n_lines + 1)]
    return _diff(
        f"diff --git a/{path} b/{path}",
        "new file mode 100644",
        "index 0000000..6666666",
        "--- /dev/null",
        f"+++ b/{path}",
        f"@@ -0,0 +1,{n_lines} @@",
        *body,
    )


MULTI_FILE = MODIFIED + RENAMED_WITH_EDIT + DELETED + ADDED + BINARY
