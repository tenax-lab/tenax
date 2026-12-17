"""``tenax.algorithms.<name>`` is the submodule in every import order (#1202).

``dmrg``, ``hotrg``, ``idmrg``, ``ipeps`` and ``trg`` are each the name of a
submodule of ``tenax.algorithms`` and of the function it defines.  The package
used to export the functions lazily under the same names.  The object that a
name gave then depended on the import order: the submodule when it loaded
first, otherwise the function.  The package now exports none of the five, so
the name is always the submodule.  The functions stay at ``tenax.<name>``.

Each order runs in a new interpreter, because ``sys.modules`` and the package
attributes keep the state of the first import.
"""

import os
import subprocess
import sys
import textwrap

import pytest

NAMES = ("dmrg", "hotrg", "idmrg", "ipeps", "trg")

# Each script prints one word per check: "module" or "function".
_ORDERS = {
    # The submodule loads first, then the package name is read.
    "submodule_first": """
        import tenax.algorithms.{name}
        from tenax.algorithms import {name} as a
        print(type(a).__name__)
    """,
    # The package name is read first, then the submodule is imported.
    "name_first": """
        from tenax.algorithms import {name} as a
        import tenax.algorithms.{name} as m
        print(type(a).__name__)
        print(type(m).__name__)
    """,
    # Attribute access on the package, with no import of the submodule.
    "attribute_only": """
        import tenax.algorithms
        print(type(tenax.algorithms.{name}).__name__)
    """,
}


def _run(script: str) -> list[str]:
    out = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(script)],
        capture_output=True,
        text=True,
        check=True,
        env={"JAX_PLATFORMS": "cpu", **os.environ},
    )
    return out.stdout.split()


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("order", sorted(_ORDERS))
def test_package_name_is_the_submodule(name, order):
    words = _run(_ORDERS[order].format(name=name))
    assert words and all(w == "module" for w in words), (order, name, words)


@pytest.mark.parametrize("name", NAMES)
def test_function_at_top_level_and_in_the_submodule(name):
    words = _run(
        f"""
        import tenax
        import tenax.algorithms.{name} as m
        print(type(tenax.{name}).__name__)
        print(tenax.{name} is m.{name})
        """
    )
    assert words == ["function", "True"], (name, words)


def test_names_are_not_exported_by_the_package():
    import tenax.algorithms as algos

    assert not set(NAMES) & set(algos.__all__)
    assert not set(NAMES) & set(algos._LAZY_IMPORTS)
