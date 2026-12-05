#!/usr/bin/env -S uv run --quiet --script
# /// script
# requires-python = ">=3.10"
# dependencies = ["tree-sitter-language-pack==1.22.1"]
# ///
import fnmatch
import os
import re
import subprocess
import sys
from pathlib import Path

from tree_sitter_language_pack import get_parser

LANGS = {
    ".swift": "swift",
    ".metal": "cpp",
    ".py": "python",
    ".pyi": "python",
    ".ts": "typescript",
    ".mts": "typescript",
    ".cts": "typescript",
    ".tsx": "tsx",
    ".js": "javascript",
    ".jsx": "javascript",
    ".mjs": "javascript",
    ".cjs": "javascript",
    ".rs": "rust",
    ".sql": "sql",
    ".sh": "bash",
    ".bash": "bash",
    ".zsh": "bash",
    ".c": "c",
    ".h": "cpp",
    ".cc": "cpp",
    ".cpp": "cpp",
    ".hpp": "cpp",
    ".m": "objc",
    ".mm": "objc",
    ".html": "html",
    ".htm": "html",
    ".css": "css",
    ".yml": "yaml",
    ".yaml": "yaml",
    ".toml": "toml",
}
NAMES = {"Dockerfile": "dockerfile"}
SHEBANGS = {"python": "python", "bash": "bash", "sh": "bash", "zsh": "bash", "node": "javascript"}

DEFAULT_EXCLUDES = [
    "**/node_modules/**",
    "**/vendor/**",
    "**/third_party/**",
    "**/Pods/**",
    "**/*.min.js",
    "**/*.generated.*",
    "**/*.pb.swift",
    "**/.beads/**",
]

KEEP = re.compile(
    r"""
    ^\#!
    | -\*-\s*coding | \bvim?:
    | \bnoqa\b | type:\s*ignore | \bpyright: | \bmypy: | \bpylint: | \bruff: | \bisort: | fmt:\s*(off|on|skip)
    | \bpragma\b | \bNOLINT | clang-format\s+(off|on)
    | swiftlint: | swift-format-ignore | swift-tools-version | sourcery:
    | eslint | oxlint | biome-ignore | prettier-ignore | deno-lint | @ts- | @jsx | @flow\b
    | ^///\s*<(reference|amd-) | [#@]__PURE__ | [#@]__NO_SIDE_EFFECTS__ | webpack[A-Z] | @vite-ignore
    | (istanbul|c8|v8)\s+ignore | sourceMappingURL= | sourceURL=
    | shellcheck | shfmt
    | \blint:(allow|ignore|disable)
    | migrate:(up|down) | \+goose | ^--\s*name:\s*\w+\s+:\w+
    | yaml-language-server: | ^\#\s*syntax= | ^\#\s*escape=
    | ^<!--\s*\[if | ^<!\[endif | ^<!--\s*(build|endbuild)
    | @generated
    | (?-i:^/\*[A-Z][A-Z0-9_]*\*/$)
    | \bcopyright\b | \blicen[cs]ed?\b | SPDX-License-Identifier
    """,
    re.X | re.I,
)
GENERATED = re.compile(rb"(?i:auto-?generated|do not edit|@generated|generated file|this file (is|was) (automatically )?generated)|(?m:^\W*GENERATED\b)")


def load_excludes(root):
    pats = list(DEFAULT_EXCLUDES)
    f = root / ".no-comments-ignore"
    if f.exists():
        pats += [l.strip() for l in f.read_text().splitlines() if l.strip()]
    return pats


def excluded(rel, pats):
    return any(fnmatch.fnmatch(rel, p) or fnmatch.fnmatch("/" + rel, p) or fnmatch.fnmatch(rel, p.removeprefix("**/")) for p in pats)


def lang_for(path):
    if path.name in NAMES:
        return NAMES[path.name]
    lang = LANGS.get(path.suffix.lower())
    if lang or path.suffix:
        return lang
    try:
        head = path.open("rb").readline(200).decode("utf-8", "replace")
    except OSError:
        return None
    if head.startswith("#!"):
        words = re.split(r"[\s/]+", head[2:].strip())
        for w in reversed(words):
            w = re.sub(r"[\d.]+$", "", w)
            if w in SHEBANGS:
                return SHEBANGS[w]
    return None


def is_generated(data):
    return bool(GENERATED.search(b"\n".join(data.split(b"\n", 12)[:12])))


DOLLAR = re.compile(rb"\$([A-Za-z_][A-Za-z0-9_]*)?\$")


def sql_lex(data, start=0, end=None, code=True):
    end = len(data) if end is None else end
    tokens, spans, i = [], [], start
    while i < end:
        c = data[i : i + 1]
        if data.startswith(b"--", i):
            j = data.find(b"\n", i, end)
            j = end if j == -1 else j
            spans.append((i, j))
            i = j
        elif data.startswith(b"/*", i):
            depth, j = 1, i + 2
            while j < end and depth:
                if data.startswith(b"/*", j):
                    depth, j = depth + 1, j + 2
                elif data.startswith(b"*/", j):
                    depth, j = depth - 1, j + 2
                else:
                    j += 1
            if depth:
                raise ValueError("unterminated block comment")
            spans.append((i, j))
            i = j
        elif c in (b"'", b'"'):
            escapes = c == b"'" and i > 0 and data[i - 1 : i] in (b"E", b"e")
            j = i + 1
            while True:
                if j >= end:
                    raise ValueError("unterminated quote")
                if escapes and data[j : j + 1] == b"\\":
                    j += 2
                    continue
                if data[j : j + 1] == c:
                    if data[j + 1 : j + 2] == c:
                        j += 2
                        continue
                    break
                j += 1
            tokens.append(data[i : j + 1])
            i = j + 1
        elif c == b"$" and (m := DOLLAR.match(data, i)) and not (i > 0 and re.match(rb"[A-Za-z0-9_]", data[i - 1 : i])):
            tag = m.group(0)
            close = data.find(tag, m.end(), end)
            if close == -1:
                raise ValueError("unterminated dollar quote")
            prev = re.findall(rb"[A-Za-z_]+", data[max(0, i - 40) : i])
            if prev and prev[-1].upper() in (b"AS", b"DO"):
                inner_tokens, inner_spans = sql_lex(data, m.end(), close)
                tokens.append(tag)
                tokens.extend(inner_tokens)
                tokens.append(tag)
                spans.extend(inner_spans)
            else:
                tokens.append(data[i : close + len(tag)])
            i = close + len(tag)
        elif c.isspace():
            i += 1
        else:
            j = i + 1
            while j < end and not data[j : j + 1].isspace() and data[j : j + 1] not in (b"'", b'"', b"$") and not data.startswith(b"--", j) and not data.startswith(b"/*", j):
                j += 1
            tokens.append(data[i:j])
            i = j
    return tokens, spans


def sql_valid(data):
    try:
        import pglast

        pglast.parse_sql(data.decode("utf-8"))
        return True
    except Exception:
        return False


def parse(lang, data):
    return get_parser(lang).parse(data)


def is_comment(node):
    return node.is_named and "comment" in node.type


def walk_comments(node, lang, base, out):
    if is_comment(node):
        out.append((base + node.start_byte, base + node.end_byte))
        return
    if lang == "html" and node.type in ("script_element", "style_element"):
        sub = "javascript" if node.type == "script_element" else "css"
        for c in node.children:
            if c.type == "raw_text":
                raw = c.text
                walk_comments(parse(sub, raw).root_node, sub, base + c.start_byte, out)
    for c in node.children:
        walk_comments(c, lang, base, out)


def pep723_ranges(data):
    keep = []
    m = re.search(rb"(?m)^# /// [a-zA-Z0-9-]+$\n(^#(| .*)$\n)*?^# ///$", data)
    if m:
        keep.append((m.start(), m.end()))
    return keep


def kept(data, s, e, lang, protected):
    if any(ps <= s and e <= pe for ps, pe in protected):
        return True
    text = data[s:e].decode("utf-8", "replace").strip()
    if s == 0 and text.startswith("#!"):
        return True
    body = re.sub(r"^(//+|/\*+|#+|--|<!--)\s*", "", text)
    return bool(KEEP.search(text) or KEEP.search(body))


def comments(data, lang):
    if lang == "sql":
        _, spans = sql_lex(data)
        return None, [(a, b) for a, b in spans if not kept(data, a, b, lang, [])]
    tree = parse(lang, data)
    out = []
    walk_comments(tree.root_node, lang, 0, out)
    protected = pep723_ranges(data) if lang == "python" else []
    return tree, [(s, e) for s, e in out if not kept(data, s, e, lang, protected)]


def removal_ranges(data, spans):
    cuts = []
    for s, e in spans:
        ls = data.rfind(b"\n", 0, s) + 1
        le = data.find(b"\n", e)
        le = len(data) if le == -1 else le
        before, after = data[ls:s], data[e:le]
        if not before.strip() and not after.strip():
            cuts.append((ls, min(le + 1, len(data)), b""))
        elif not after.strip():
            hs = s
            while hs > ls and data[hs - 1] in b" \t":
                hs -= 1
            cuts.append((hs, e, b""))
        elif not before.strip():
            te = e
            while te < le and data[te] in b" \t":
                te += 1
            cuts.append((s, te, b""))
        else:
            need_space = s > ls and data[s - 1] not in b" \t" and data[e] not in b" \t"
            cuts.append((s, e, b" " if need_space else b""))
    cuts.sort()
    merged = []
    for s, e, r in cuts:
        if merged and s < merged[-1][1]:
            ps, pe, pr = merged[-1]
            merged[-1] = (ps, max(pe, e), pr)
        else:
            merged.append((s, e, r))
    return merged


def apply(data, cuts):
    out, pos, removed_line_at = [], 0, []
    for s, e, r in cuts:
        out.append(data[pos:s])
        out.append(r)
        if e > s and data[e - 1 : e] == b"\n" and (s == 0 or data[s - 1 : s] == b"\n"):
            removed_line_at.append(sum(map(len, out)))
        pos = e
    out.append(data[pos:])
    new = b"".join(out)
    for at in reversed(removed_line_at):
        if at < len(new) and new[at : at + 1] == b"\n" and (at == 0 or new[at - 2 : at] == b"\n\n" or at == 1):
            new = new[:at] + new[at + 1 :]
    new = new.lstrip(b"\n") if not new.startswith(b"#!") else new
    new = re.sub(rb"\n{3,}", b"\n\n", new) if removed_line_at else new
    if data.endswith(b"\n") and not new.endswith(b"\n") and new:
        new += b"\n"
    return new


def error_ranges(tree):
    out = []

    def go(n):
        if n.type == "ERROR" or n.is_missing:
            out.append((n.start_byte, n.end_byte))
            return
        if n.has_error:
            for c in n.children:
                go(c)

    go(tree.root_node)
    return out


def process_sql(path, data, spans, lines):
    try:
        before, _ = sql_lex(data)
    except ValueError:
        return "parse-error", lines
    new = apply(data, removal_ranges(data, spans))
    try:
        after, left = sql_lex(new)
    except ValueError:
        return "unsafe", lines
    if [t for t in before] != after or [s for s in left if not kept(new, *s, "sql", [])]:
        return "unsafe", lines
    if sql_valid(data) and not sql_valid(new):
        return "unsafe", lines
    path.write_bytes(new)
    return "stripped", lines


def signature(tree, lang, data):
    leaves, errors = [], 0

    def go(n):
        nonlocal errors
        if n.type == "ERROR" or n.is_missing:
            errors += 1
        if is_comment(n):
            return
        if lang == "html" and n.type == "raw_text" and n.parent and n.parent.type in ("script_element", "style_element"):
            sub = "javascript" if n.parent.type == "script_element" else "css"
            raw = data[n.start_byte : n.end_byte]
            sub_leaves, sub_errors = signature(parse(sub, raw), sub, raw)
            leaves.extend(sub_leaves)
            errors += sub_errors
            return
        if n.child_count == 0:
            leaves.append((n.type, data[n.start_byte : n.end_byte]))
            return
        leaves.append(("<enter>", n.type.encode()))
        if lang == "python" and n.type == "block":
            leaves.append(("<block>", n.start_point[1].to_bytes(4, "big")))
        for c in n.children:
            go(c)
        leaves.append(("<exit>", n.type.encode()))

    go(tree.root_node)
    return leaves, errors


def process(path, lang, write):
    data = path.read_bytes()
    try:
        data.decode("utf-8")
    except UnicodeDecodeError:
        return "skip-binary", []
    if is_generated(data):
        return "skip-generated", []
    try:
        tree, spans = comments(data, lang)
    except ValueError:
        return "parse-error", []
    if not spans:
        return "clean", []
    lines = [data.count(b"\n", 0, s) + 1 for s, _ in spans]
    if not write:
        return "dirty", lines
    if lang == "sql":
        return process_sql(path, data, spans, lines)
    before_sig, before_err = signature(tree, lang, data)
    if before_err:
        errs = error_ranges(tree)
        lo = lambda b: data.rfind(b"\n", 0, b) + 1
        hi = lambda b: (data.find(b"\n", b) + 1) or len(data)
        near = any(lo(es) <= ce and cs <= hi(ee) for cs, ce in spans for es, ee in errs)
        if near and not os.environ.get("NO_COMMENTS_FORCE"):
            return "parse-error", lines
    new = apply(data, removal_ranges(data, spans))
    new_tree = parse(lang, new)
    after_sig, after_err = signature(new_tree, lang, new)
    kept_sig = [l for l in before_sig]
    if after_err != before_err or after_sig != kept_sig:
        return "unsafe", lines
    _, left = comments(new, lang)
    if left:
        return "unsafe", lines
    path.write_bytes(new)
    return "stripped", lines


def tracked_files(root):
    out = subprocess.run(["git", "-C", str(root), "ls-files", "-z"], capture_output=True, check=True).stdout
    return [p for p in out.decode().split("\0") if p]


def main():
    args = sys.argv[1:]
    if not args or args[0] not in ("check", "strip"):
        print("usage: no_comments.py check|strip [files...]", file=sys.stderr)
        return 2
    write = args[0] == "strip"
    root = Path(subprocess.run(["git", "rev-parse", "--show-toplevel"], capture_output=True, text=True, check=True).stdout.strip())
    pats = load_excludes(root)
    files = args[1:] or tracked_files(root)
    status = {}
    failures = []
    for rel in files:
        p = (root / rel) if not os.path.isabs(rel) else Path(rel)
        relp = os.path.relpath(p, root)
        if not p.is_file() or p.is_symlink() or excluded(relp, pats):
            continue
        lang = lang_for(p)
        if not lang:
            continue
        st, lines = process(p, lang, write)
        status[st] = status.get(st, 0) + 1
        if st in ("dirty", "parse-error", "unsafe"):
            failures.append((relp, st, lines))
    for relp, st, lines in failures:
        shown = ",".join(map(str, lines[:10])) + ("…" if len(lines) > 10 else "")
        label = "comments at lines" if st == "dirty" else st + ", not changed; comments at lines"
        print(f"{relp}: {label} {shown}")
    summary = " ".join(f"{k}={v}" for k, v in sorted(status.items()))
    print(f"no-comments: {summary}", file=sys.stderr)
    if failures:
        if not write:
            print("Comments are not allowed in this repository. Run scripts/no_comments.py strip to remove them.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
