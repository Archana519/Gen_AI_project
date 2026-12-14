import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from mascg.swe import (apply_function_edits, parse_function_edits, chunk_file_named)  # noqa: E402

SRC = '''import functools


def top(x):
    return x + 1


class A:
    def m(self, x):
        return x

    @functools.lru_cache()
    def cached(self, y):
        # old
        return y

    class Inner:
        def deep(self):
            return 1


@functools.wraps(top)
def deco(z):
    return z
'''


def repo(tmp_path):
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg" / "mod.py").write_text(SRC)
    return tmp_path


def run(tmp_path, answer):
    d = repo(tmp_path)
    names = {"pkg/mod.py": [q for q, *_ in chunk_file_named(SRC)]}
    ok, err = apply_function_edits(d, parse_function_edits(answer), {"pkg/mod.py"}, names)
    return ok, err, (d / "pkg" / "mod.py").read_text()


def test_method_reindent(tmp_path):
    ans = "<<<<<<< FUNCTION pkg/mod.py::A.m\ndef m(self, x):\n    return x * 2\n>>>>>>> END"
    ok, err, out = run(tmp_path, ans)
    assert ok, err
    assert "    def m(self, x):\n        return x * 2\n" in out
    assert "def cached" in out


def test_decorated_replaces_decorator_line(tmp_path):
    ans = ("```python\n<<<<<<< FUNCTION ./pkg/mod.py::A.cached\n    @functools.lru_cache()\n"
           "    def cached(self, y):\n        return y + 1\n>>>>>>> END\n```")
    ok, err, out = run(tmp_path, ans)
    assert ok, err
    assert out.count("lru_cache") == 1  # decorator replaced, not duplicated
    assert "# old" not in out and "return y + 1" in out


def test_top_level_and_decorated_function(tmp_path):
    ans = ("<<<<<<< FUNCTION pkg/mod.py::top\ndef top(x):\n    return x + 100\n>>>>>>> END\n"
           "<<<<<<< FUNCTION mod.py::deco\n@functools.wraps(top)\ndef deco(z):\n    return -z\n"
           ">>>>>>> END")
    ok, err, out = run(tmp_path, ans)
    assert ok, err
    assert "return x + 100" in out and "return -z" in out and "return z\n" not in out


def test_nested_class_and_missing_end(tmp_path):
    ans = "<<<<<<< FUNCTION pkg/mod.py::A.Inner.deep\ndef deep(self):\n    return 2\n"
    ok, err, out = run(tmp_path, ans)
    assert ok, err
    assert "        def deep(self):\n            return 2\n" in out


def test_unknown_name_lists_valid(tmp_path):
    ok, err, out = run(tmp_path, "<<<<<<< FUNCTION pkg/mod.py::nope\ndef nope():\n    pass\n>>>>>>> END")
    assert not ok and "A.m" in err and out == SRC


def test_syntax_error_rejected(tmp_path):
    ok, err, _ = run(tmp_path, "<<<<<<< FUNCTION pkg/mod.py::top\ndef top(x:\n    return\n>>>>>>> END")
    assert not ok and "compile" in err


def test_new_function_after(tmp_path):
    ok, err, out = run(tmp_path, "<<<<<<< FUNCTION pkg/mod.py::NEW_FUNCTION_AFTER::top\n"
                                 "def helper():\n    return 0\n>>>>>>> END")
    assert ok, err
    assert "def helper():\n    return 0\n" in out and "def top" in out


def test_echo_format_parsed():
    from mascg.swe import parse_function_edits
    t = ("### FILE: a/b.py  FUNCTION: C.f  (lines 1-3)\n```python\n    def f(self):\n        return 2\n```\n")
    assert parse_function_edits(t) == [("a/b.py", "C.f", "    def f(self):\n        return 2")]
