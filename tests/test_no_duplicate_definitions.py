"""Guard against duplicate definitions (#926).

A second ``class Foo`` / ``def foo`` at the same scope silently shadows the
first: the earlier one is dead code, and a caller that imported it before the
rebinding keeps an object that differs from the one every later import sees.
``test_ctm_tensor_return_info`` pins one such class by import identity; this
test scans the whole package so the next one is caught without anyone knowing
to look.

Scope: top-level and class-level ``class`` / ``def`` / ``async def`` names per
module.  A property's getter, setter and deleter legitimately share one name:
a plain ``def``, ``@property`` and ``@x.getter`` share the getter slot, and
``@x.setter`` / ``@x.deleter`` on ``def x`` each have their own (a setter
decorated from another property's name rebinds ``x`` and counts as a getter),
so a second definition in any slot is flagged.  ``typing.overload``
declarations are allowed before their implementation (one after it replaces
the implementation and is flagged), and the throwaway name ``_`` is skipped.
A name counts as ``typing.overload`` only if the module imports it as such
(#1122): a home-made decorator called ``overload`` is an ordinary decorator.

Each branch of an ``if`` / ``try`` / ``match``, each loop and ``with`` body,
and each function body is scanned as a block of its own (#1122).  A
duplicate inside one block is flagged.  The same name in two branches, or in
a branch and the enclosing scope, is not: ``try: def f`` / ``except
ImportError: def f`` and an ``if`` that overrides a default are legitimate
conditional definitions.
"""

from __future__ import annotations

import ast
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src" / "tenax"


def _overload_names(tree) -> tuple[set[str], set[str]]:
    """Names that mean ``typing.overload`` in this module.

    Returns ``(bare, modules)``: ``bare`` holds the local names bound by
    ``from typing import overload [as ov]`` (also ``typing_extensions``), and
    ``modules`` the local names of ``import typing [as t]``, so ``@ov`` and
    ``@t.overload`` resolve like ``@overload`` and ``@typing.overload``.

    Only the module's own imports seed these sets (#1122): a module that
    defines its own ``overload`` decorator does not get typing's exemption.
    ``from typing import *`` binds ``overload`` too.
    """
    bare: set[str] = set()
    modules: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module in (
            "typing",
            "typing_extensions",
        ):
            for alias in node.names:
                if alias.name in ("overload", "*"):
                    bare.add(
                        "overload" if alias.name == "*" else alias.asname or alias.name
                    )
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name in ("typing", "typing_extensions"):
                    modules.add(alias.asname or alias.name)
    return bare, modules


def _is_overload(node, names) -> bool:
    bare, modules = names
    for dec in getattr(node, "decorator_list", []):
        if isinstance(dec, ast.Name) and dec.id in bare:
            return True
        if (
            isinstance(dec, ast.Attribute)
            and dec.attr == "overload"
            and isinstance(dec.value, ast.Name)
            and dec.value.id in modules
        ):
            return True
    return False


def _accessor_kind(node) -> str:
    """The name slot a definition occupies: ``"setter"``, ``"deleter"`` or
    ``"get"``.

    A property's getter, setter and deleter share one name.  A plain ``def``,
    ``@property`` and ``@x.getter`` all occupy the getter slot (each replaces
    the attribute's getter), so a second definition of any of them shadows
    the first; ``@x.setter`` and ``@x.deleter`` each get a slot of their own.
    """
    for dec in getattr(node, "decorator_list", []):
        if (
            isinstance(dec, ast.Attribute)
            and dec.attr in ("setter", "deleter")
            and isinstance(dec.value, ast.Name)
            and dec.value.id == node.name
        ):
            return dec.attr
    # Anything else rebinds the name: a plain def, @property, @x.getter, and
    # also @y.setter on ``def x`` (which replaces x with a property derived
    # from y, discarding x's getter -- a mistyped property name).
    return "get"


_DEFS = (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)


def _sub_blocks(node):
    """The statement blocks nested in a compound statement, one per branch."""
    if isinstance(node, (ast.If, ast.For, ast.AsyncFor, ast.While)):
        return [node.body, node.orelse]
    if isinstance(node, (ast.With, ast.AsyncWith)):
        return [node.body]
    if isinstance(node, (ast.Try, getattr(ast, "TryStar", ast.Try))):
        return [
            node.body,
            *(h.body for h in node.handlers),
            node.orelse,
            node.finalbody,
        ]
    if isinstance(node, ast.Match):
        return [case.body for case in node.cases]
    return []


def _scope_duplicates(body, scope, names):
    seen: dict[tuple[str, str], int] = {}
    out = []
    for node in body:
        for block in _sub_blocks(node):
            # Its own block: a branch may redefine a name of this scope.
            out.extend(_scope_duplicates(block, scope, names))
        if not isinstance(node, _DEFS):
            continue
        # ``_`` is the conventional throwaway name (e.g. repeated
        # ``@func.register def _(...)`` with functools.singledispatch).
        if node.name != "_":
            key = (node.name, _accessor_kind(node))
            label = node.name if key[1] == "get" else f"{node.name}.{key[1]}"
            if _is_overload(node, names):
                # Overload declarations legitimately precede their
                # implementation; one AFTER it replaces the implementation
                # with typing's overload dummy (calls raise
                # NotImplementedError), so it is flagged.
                if key in seen:
                    out.append(
                        f"{scope}{label} (lines {seen[key]} and {node.lineno}, "
                        "@overload after the implementation)"
                    )
            elif key in seen:
                out.append(f"{scope}{label} (lines {seen[key]} and {node.lineno})")
            else:
                seen[key] = node.lineno
        if isinstance(node, ast.ClassDef):
            out.extend(_scope_duplicates(node.body, f"{scope}{node.name}.", names))
        else:
            out.extend(
                _scope_duplicates(node.body, f"{scope}{node.name}.<locals>.", names)
            )
    return out


def find_duplicate_definitions(root: Path) -> list[str]:
    """Return ``path: name (lines a and b)`` for every repeated definition."""
    found = []
    for path in sorted(root.rglob("*.py")):
        tree = ast.parse(path.read_text(), filename=str(path))
        found.extend(
            f"{path.relative_to(root)}: {d}"
            for d in _scope_duplicates(tree.body, "", _overload_names(tree))
        )
    return found


def test_no_duplicate_definitions_in_src():
    dups = find_duplicate_definitions(SRC)
    assert not dups, "duplicate definitions shadow each other:\n" + "\n".join(dups)


def test_scanner_catches_a_duplicated_class_and_function(tmp_path):
    """Mutation check: the scanner must flag what it exists to flag."""
    (tmp_path / "clean.py").write_text(
        "class A:\n"
        "    @property\n    def x(self): return 1\n"
        "    @x.setter\n    def x(self, v): pass\n"
        "from typing import overload\n"
        "@overload\ndef f(a: int) -> int: ...\n"
        "@overload\ndef f(a: str) -> str: ...\n"
        "def f(a): return a\n"
        "from typing import overload as ov\n"
        "import typing as t\n"
        "@ov\ndef k(a: int) -> int: ...\n"
        "@t.overload\ndef k(a: str) -> str: ...\n"
        "def k(a): return a\n"
    )
    assert find_duplicate_definitions(tmp_path) == []

    (tmp_path / "bad.py").write_text(
        "class Foo:\n    def m(self): pass\n    def m(self): pass\n"
        "class Foo: pass\n"
        "def g(): pass\ndef g(): pass\n"
        "class P:\n"
        "    @property\n    def x(self): return 1\n"
        "    @x.setter\n    def x(self, v): pass\n"
        "    @x.setter\n    def x(self, v): pass\n"
        "class Q:\n"
        "    @property\n    def y(self): return 1\n"
        "    @y.getter\n    def y(self): return 2\n"
        "class R:\n"
        "    def z(self): return 1\n"
        "    @property\n    def z(self): return 2\n"
        "class S:\n"
        "    @property\n    def x(self): return 1\n"
        "    @property\n    def y(self): return 2\n"
        "    @y.setter\n    def x(self, v): pass\n"
        "from typing import overload\n"
        "@overload\ndef h(a: int) -> int: ...\n"
        "def h(a): return a\n"
        "@overload\ndef h(a: str) -> str: ...\n"
    )
    dups = find_duplicate_definitions(tmp_path)
    assert any("Foo (lines 1 and 4)" in d for d in dups), dups
    assert any("g (lines 5 and 6)" in d for d in dups), dups
    assert any("Foo.m" in d for d in dups), dups
    assert any("P.x.setter (lines 11 and 13)" in d for d in dups), dups
    assert any(d.endswith("Q.y (lines 16 and 18)") for d in dups), dups
    assert any(d.endswith("R.z (lines 20 and 22)") for d in dups), dups
    assert any(d.endswith("S.x (lines 25 and 29)") for d in dups), dups
    assert any(
        "h (lines 33 and 35, @overload after the implementation)" in d for d in dups
    ), dups


def test_home_made_overload_decorator_is_not_typing_overload(tmp_path):
    """#1122 item 1: only an import of ``typing.overload`` exempts a name."""
    (tmp_path / "own.py").write_text(
        "def overload(f): return f\n"
        "@overload\ndef f(a): return 1\n"
        "@overload\ndef f(a): return 2\n"
    )
    dups = find_duplicate_definitions(tmp_path)
    assert any(d.endswith("f (lines 3 and 5)") for d in dups), dups


def test_star_import_of_typing_still_exempts_overload(tmp_path):
    (tmp_path / "star.py").write_text(
        "from typing import *\n"
        "@overload\ndef f(a: int) -> int: ...\n"
        "def f(a): return a\n"
    )
    assert find_duplicate_definitions(tmp_path) == []


def test_duplicates_inside_one_block_are_flagged(tmp_path):
    """#1122 item 2: a branch, a handler and a function body are blocks too."""
    (tmp_path / "blocks.py").write_text(
        "import sys\n"  # 1
        "if sys.version_info >= (3, 11):\n"  # 2
        "    def a(): pass\n"  # 3
        "    def a(): pass\n"  # 4
        "try:\n"  # 5
        "    import numpy\n"  # 6
        "except ImportError:\n"  # 7
        "    def b(): pass\n"  # 8
        "    def b(): pass\n"  # 9
        "def outer():\n"  # 10
        "    def inner(): pass\n"  # 11
        "    def inner(): pass\n"  # 12
        "    return inner\n"  # 13
        "class K:\n"  # 14
        "    def m(self):\n"  # 15
        "        def h(): pass\n"  # 16
        "        def h(): pass\n"  # 17
        "with open(__file__):\n"  # 18
        "    def c(): pass\n"  # 19
        "    def c(): pass\n"  # 20
    )
    dups = find_duplicate_definitions(tmp_path)
    for expected in (
        "a (lines 3 and 4)",
        "b (lines 8 and 9)",
        "outer.<locals>.inner (lines 11 and 12)",
        "K.m.<locals>.h (lines 16 and 17)",
        "c (lines 19 and 20)",
    ):
        assert any(d.endswith(expected) for d in dups), (expected, dups)
    assert len(dups) == 5, dups


def test_conditional_definitions_across_blocks_are_allowed(tmp_path):
    """The legitimate patterns the old scope rule protected stay clean."""
    (tmp_path / "cond.py").write_text(
        "import sys\n"
        "try:\n"
        "    from fast import f\n"
        "except ImportError:\n"
        "    def f(): return 0\n"
        "try:\n"
        "    def g(): return 1\n"
        "except ImportError:\n"
        "    def g(): return 0\n"
        "def h(): return 0\n"
        "if sys.platform == 'darwin':\n"
        "    def h(): return 1\n"
        "else:\n"
        "    def h(): return 2\n"
        "def outer():\n"
        "    def h(): return 3\n"
        "    return h\n"
    )
    assert find_duplicate_definitions(tmp_path) == []
