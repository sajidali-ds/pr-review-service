import re

from app.schemas.diff import DiffLine, FileDiff, Hunk

# "@@ -10,7 +10,8 @@ optional section text"
#   -10,7  -> the hunk covers 7 lines of the OLD file starting at line 10
#   +10,8  -> the hunk covers 8 lines of the NEW file starting at line 10
# A missing count means 1 ("@@ -5 +5 @@"). A count of 0 means that side has no lines in
# this hunk (pure insertion/deletion), and the start is the line *before* the change.
_HUNK_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@ ?(.*)$")
_SAME_PATH_RE = re.compile(r"^diff --git a/(.+) b/\1$")  # unambiguous even if the path has spaces
_ANY_PATH_RE = re.compile(r"^diff --git a/(.+?) b/(.+)$")


def parse_diff(diff_text: str) -> list[FileDiff]:
    """Turn GitHub's unified diff text into FileDiff objects with line numbers and positions."""
    # split("\n"), not splitlines(): splitlines also cuts on \r, \x0c, \u2028 ... which can
    # appear *inside* a line of code and would corrupt the numbering.
    lines = diff_text.split("\n")
    if lines and lines[-1] == "":
        lines.pop()  # the final newline of the text, not a diff line

    files: list[FileDiff] = []
    file: FileDiff | None = None
    hunk: Hunk | None = None
    old_no = new_no = rem_old = rem_new = 0
    position = -1  # -1 until we see this file's first @@ line, which is position 0

    for raw in lines:
        if raw.startswith("diff --git "):
            file = _new_file(raw)
            files.append(file)
            hunk = None
            position = -1
            continue
        if file is None:
            continue  # anything before the first file header

        if hunk is not None:
            if raw.startswith("\\"):  # "\ No newline at end of file"
                position += 1
                hunk.lines.append(DiffLine(kind="meta", content=raw, position=position))
                continue
            # Trust the counts from the @@ header to know where the hunk ends. That way a
            # removed line like "-- comment" (shown as "--- comment") is not mistaken for
            # a "--- a/file" header.
            if (rem_old > 0 or rem_new > 0) and (raw == "" or raw[0] in " +-"):
                position += 1
                marker, text = (raw[0], raw[1:]) if raw else (" ", "")  # "" = blank context line
                if marker == "+":
                    line = DiffLine(kind="added", content=text, new_line=new_no, position=position)
                    new_no += 1
                    rem_new -= 1
                elif marker == "-":
                    line = DiffLine(
                        kind="removed", content=text, old_line=old_no, position=position
                    )
                    old_no += 1
                    rem_old -= 1
                else:
                    line = DiffLine(
                        kind="context",
                        content=text,
                        old_line=old_no,
                        new_line=new_no,
                        position=position,
                    )
                    old_no += 1
                    new_no += 1
                    rem_old -= 1
                    rem_new -= 1
                hunk.lines.append(line)
                continue
            hunk = None  # hunk is complete (or the diff was cut short): handle as a header line

        match = _HUNK_RE.match(raw)
        if match:
            old_start, old_count, new_start, new_count = (
                int(match[1]),
                int(match[2] or 1),
                int(match[3]),
                int(match[4] or 1),
            )
            position += 1
            hunk = Hunk(
                header=raw,
                old_start=old_start,
                old_count=old_count,
                new_start=new_start,
                new_count=new_count,
                position=position,
            )
            file.hunks.append(hunk)
            old_no, new_no, rem_old, rem_new = old_start, new_start, old_count, new_count
            continue

        _apply_header_line(file, raw)

    return files


def _new_file(raw: str) -> FileDiff:
    same = _SAME_PATH_RE.match(raw)
    if same:
        return FileDiff(path=same[1])
    other = _ANY_PATH_RE.match(raw)
    return FileDiff(path=other[2] if other else raw[len("diff --git ") :])


def _apply_header_line(file: FileDiff, raw: str) -> None:
    """Lines between 'diff --git' and the first '@@': mode, rename, binary info, ---/+++."""
    if raw.startswith("new file mode"):
        file.status = "added"
    elif raw.startswith("deleted file mode"):
        file.status = "deleted"
    elif raw.startswith("rename from "):
        file.old_path = raw[len("rename from ") :]
        file.status = "renamed"
    elif raw.startswith("rename to "):
        file.path = raw[len("rename to ") :]
    elif raw.startswith("Binary files ") or raw.startswith("GIT binary patch"):
        file.is_binary = True
    elif raw == "+++ /dev/null":
        file.status = "deleted"
    elif raw.startswith("+++ b/"):
        file.path = raw[len("+++ b/") :].split("\t")[0]
