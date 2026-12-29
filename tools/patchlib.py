"""Exact text edits that keep a file's own line endings (most GARLIC files use CRLF).
patch(path, [(old, new), ...]): every `old` must occur exactly once, otherwise nothing is written."""


def _read(path):
    raw = open(path, "rb").read()
    return raw.decode("utf8"), (b"\r\n" in raw)


def _nl(s, crlf):
    s = s.replace("\r\n", "\n")
    return s.replace("\n", "\r\n") if crlf else s


def patch(path, edits):
    text, crlf = _read(path)
    for old, new in edits:
        old, new = _nl(old, crlf), _nl(new, crlf)
        n = text.count(old)
        if n != 1:
            raise SystemExit("%s: expected exactly 1 match, found %d: %r" % (path, n, old[:100]))
        text = text.replace(old, new)
    open(path, "wb").write(text.encode("utf8"))


def show(path, start, end):
    text, _ = _read(path)
    for i, line in enumerate(text.replace("\r\n", "\n").split("\n")[start - 1:end], start):
        print("%4d %s" % (i, line))
