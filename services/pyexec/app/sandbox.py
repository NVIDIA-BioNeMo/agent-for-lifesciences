# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Sandboxed Python execution environment.

Provides secure code execution with restricted access to system resources
while allowing scientific computing with numpy, scipy, and rdkit.

Supports the Aevom data store integration, allowing code to load stored
molecular data (PDB, SDF, selections) via the `aevom` client.
"""

import ast
import inspect as _inspect
import operator as _operator
import pydoc
import re
import sys
import io
import signal
import tokenize
import traceback
import types
from contextlib import redirect_stdout, redirect_stderr
from dataclasses import dataclass
from typing import Any, Optional
from RestrictedPython import compile_restricted, safe_builtins, PrintCollector
from RestrictedPython.Guards import (
    safe_globals,
    guarded_iter_unpack_sequence,
    guarded_unpack_sequence,
)
from RestrictedPython.Eval import default_guarded_getitem
from RestrictedPython.transformer import RestrictingNodeTransformer, copy_locations

# Dunder attributes sandbox code may read, so it can learn an unfamiliar API the
# usual way (f.__doc__, type(x).__name__, fn.__annotations__). RestrictedPython
# rejects every attribute starting with "_" at compile time; these are read-only
# documentation, not the escape chain (__class__, __mro__, __subclasses__,
# __globals__, __dict__, ...), which stays blocked here and in _guarded_getattr.
READABLE_DUNDERS = frozenset({
    "__doc__", "__name__", "__qualname__", "__module__", "__annotations__",
    "__signature__", "__version__", "__all__", "__file__",
})

# Marks an optional argument that was not passed (getattr's default, help's object).
_MISSING = object()

# What to use instead of a dunder that stays blocked.
_DUNDER_ALTERNATIVES = {
    "__class__": "use type(x)",
    "__dict__": "use dir(x) to list names and help(x) to read about them",
    "__mro__": "use help(type(x)) to see the class and its bases",
    "__bases__": "use help(type(x)) to see the class and its bases",
    "__subclasses__": "use help(x) to read about a class",
    "__globals__": "use help(fn) to read about a function",
    "__code__": "use help(fn) or inspect.signature(fn)",
    "__init__": "use help(cls) or inspect.signature(cls) for its arguments",
}


# Mapping from AST augmented-assignment operator types to token strings.
_AST_AUGASSIGN_OPS: dict[type, str] = {
    ast.Add: "+=",
    ast.Sub: "-=",
    ast.Mult: "*=",
    ast.MatMult: "@=",
    ast.Div: "/=",
    ast.FloorDiv: "//=",
    ast.Mod: "%=",
    ast.Pow: "**=",
    ast.LShift: "<<=",
    ast.RShift: ">>=",
    ast.BitOr: "|=",
    ast.BitXor: "^=",
    ast.BitAnd: "&=",
}

_RUNTIME_INPLACE_OPS = {
    "+=": _operator.iadd,
    "-=": _operator.isub,
    "*=": _operator.imul,
    "@=": _operator.imatmul,
    "/=": _operator.itruediv,
    "//=": _operator.ifloordiv,
    "%=": _operator.imod,
    "**=": _operator.ipow,
    "<<=": _operator.ilshift,
    ">>=": _operator.irshift,
    "|=": _operator.ior,
    "^=": _operator.ixor,
    "&=": _operator.iand,
}


def _augassign_sub(container: Any, key: Any, op_str: str, rhs: Any) -> Any:
    """Guarded runtime helper for ``container[key] <op>= rhs``.

    ``container`` has already passed ``_write_guard`` before reaching here, so
    only ``list``, ``dict`` (including ``Counter`` and ``defaultdict``),
    ``set``, ``np.ndarray``, ``pd.DataFrame``, and ``pd.Series`` can be
    mutated.
    """
    current = default_guarded_getitem(container, key)
    updated = _RUNTIME_INPLACE_OPS[op_str](current, rhs)
    container[key] = updated
    return container


class ScientificComputingTransformer(RestrictingNodeTransformer):
    """Custom RestrictedPython transformer optimized for scientific computing.
    
    This transformer relaxes certain restrictions that are overly burdensome
    for scientific computing code while maintaining security-critical guards.
    
    Relaxed restrictions:
    - Augmented assignments (+=, -=, *=, etc.) on simple names and guarded subscripts
    - `nonlocal` statements (useful for closures)
    - Function calls with *args/**kwargs (common in scientific APIs)
    - Reading the documentation dunders in READABLE_DUNDERS (obj.__doc__, ...)
    
    Maintained restrictions:
    - Attribute access guarding (_getattr_, _write_) and attribute aug-assign ban
    - Subscript access guarding (_getitem_, _write_)
    - Iteration guarding (_getiter_)
    - Protected name access (names starting with _, apart from the readable dunders)
    - exec/eval prohibition
    - Import restrictions (handled separately by _guarded_import)
    """

    def _slice_to_expr(self, slice_node: ast.AST) -> ast.expr:
        """Convert an ``ast.Subscript.slice`` (including ``ast.Slice`` or tuple of slices) into a value expression."""
        if isinstance(slice_node, ast.Slice):
            lower = (
                self.visit(slice_node.lower)
                if slice_node.lower is not None
                else ast.Constant(value=None)
            )
            upper = (
                self.visit(slice_node.upper)
                if slice_node.upper is not None
                else ast.Constant(value=None)
            )
            step = (
                self.visit(slice_node.step)
                if slice_node.step is not None
                else ast.Constant(value=None)
            )
            call = ast.Call(
                func=ast.Name(id="slice", ctx=ast.Load()),
                args=[lower, upper, step],
                keywords=[],
            )
            copy_locations(call, slice_node)
            return call
        if isinstance(slice_node, ast.Tuple):
            tup = ast.Tuple(
                elts=[self._slice_to_expr(elt) for elt in slice_node.elts],
                ctx=ast.Load(),
            )
            copy_locations(tup, slice_node)
            return tup
        return self.visit(slice_node)

    def visit_AugAssign(self, node):
        """Allow augmented assignments on simple names and guarded subscripts.

        - ``obj.attr += 1`` remains forbidden (attribute mutation security guard).
        - ``container[key] += rhs`` is rewritten to
          ``_augassign_sub_(_write_(container), key_expr, '+=', rhs)``, enforcing
          both ``_write_guard`` and ``default_guarded_getitem``.
        - ``x += 1`` passes through unchanged for simple ``ast.Name`` targets.
        """
        # Forbid augmented assignment of attributes (security concern)
        if isinstance(node.target, ast.Attribute):
            self.error(node, "Augmented assignment of attributes is not allowed.")
            return node

        # Rewrite subscript augmented assignment through _write_ + _augassign_sub_
        if isinstance(node.target, ast.Subscript):
            op_str = _AST_AUGASSIGN_OPS.get(type(node.op))
            if op_str is None:
                self.error(node, f"Unsupported augmented operator: {type(node.op).__name__}")
                return node
            visited_container = self.visit(node.target.value)
            visited_slice = self._slice_to_expr(node.target.slice)
            visited_rhs = self.visit(node.value)
            write_call = ast.Call(
                func=ast.Name(id="_write_", ctx=ast.Load()),
                args=[visited_container],
                keywords=[],
            )
            copy_locations(write_call, node.target)
            aug_call = ast.Call(
                func=ast.Name(id="_augassign_sub_", ctx=ast.Load()),
                args=[
                    write_call,
                    visited_slice,
                    ast.Constant(value=op_str),
                    visited_rhs,
                ],
                keywords=[],
            )
            expr_stmt = ast.Expr(value=aug_call)
            copy_locations(aug_call, node)
            copy_locations(expr_stmt, node)
            ast.fix_missing_locations(expr_stmt)
            return expr_stmt

        # Allow augmented assignment of simple names (x += 1)
        return self.node_contents_visit(node)
    
    def visit_Nonlocal(self, node):
        """Allow `nonlocal` statements.
        
        The default RestrictedPython behavior forbids `nonlocal` entirely.
        
        For scientific computing, `nonlocal` is useful for closures and
        callbacks, which are common patterns. The security risk is minimal
        since nonlocal only affects the enclosing scope within the same
        code execution context.
        """
        # Just visit and allow - don't call self.not_allowed(node)
        return self.node_contents_visit(node)
    
    def visit_Call(self, node):
        """Allow function calls with *args and **kwargs without transformation.
        
        The default RestrictedPython behavior transforms:
            func(*args, **kwargs)  ->  _apply_(func, *args, **kwargs)
        
        This requires providing an _apply_ guard function.
        
        For scientific computing, *args and **kwargs are extremely common
        (numpy, scipy, rdkit all use them extensively). We allow them
        to pass through unchanged.
        
        We still maintain the prohibition on exec() and eval().
        """
        import ast
        
        # Still forbid exec and eval
        if isinstance(node.func, ast.Name):
            if node.func.id == 'exec':
                self.error(node, 'Exec calls are not allowed.')
            elif node.func.id == 'eval':
                self.error(node, 'Eval calls are not allowed.')
        
        # Visit child nodes but don't wrap in _apply_
        return self.node_contents_visit(node)

    def visit_Attribute(self, node):
        """Let documentation dunders be read; reject other "_" attributes with a pointer.

        A read of an allowed dunder becomes ``_getattr_(obj, name)`` exactly as
        RestrictedPython rewrites any other attribute read, so the runtime guard
        still sees it. Stores and deletes, and every other "_" name, are
        rejected as before.
        """
        import ast

        if node.attr in READABLE_DUNDERS and isinstance(node.ctx, ast.Load):
            node = self.node_contents_visit(node)
            new_node = ast.Call(
                func=ast.Name("_getattr_", ast.Load()),
                args=[node.value, ast.Constant(node.attr)],
                keywords=[],
            )
            copy_locations(new_node, node)
            return new_node
        if node.attr.startswith("_") and node.attr != "_":
            if node.attr in READABLE_DUNDERS:
                self.error(node, f'"{node.attr}" can be read but not assigned or deleted.')
            else:
                hint = _DUNDER_ALTERNATIVES.get(
                    node.attr,
                    "names starting with \"_\" are private; use dir(x) and help(x)",
                )
                self.error(
                    node,
                    f'"{node.attr}" is not accessible in the sandbox: {hint}. '
                    f"Readable: {', '.join(sorted(READABLE_DUNDERS))}.",
                )
            return node
        return super().visit_Attribute(node)


def _print_factory():
    """Create a print collector that mimics print() behavior.
    
    RestrictedPython transforms print() calls to use _print_().
    We need to provide a _print_ factory that returns a callable.
    The PrintCollector accumulates output and stores it in 'printed'.
    """
    return PrintCollector

from .aevom_client import AevomClient, create_client


class TimeoutError(Exception):
    """Raised when code execution exceeds the time limit."""
    pass


class SandboxError(Exception):
    """Raised when sandbox security is violated."""
    pass


def _rdkit_exception_hint(exc: BaseException) -> str:
    """Actionable chemistry hint for common RDKit sanitization / valence crashes."""
    msg = str(exc)
    exc_name = type(exc).__name__
    if "RingInfo not initialized" in msg:
        return (
            "\nHint: RDKit's RingInfo is cleared after RWMol atom/bond edits or "
            "MolFromSmiles(..., sanitize=False). Call Chem.SanitizeMol(mol) "
            "(or aevom.sanitize_mol(mol), or Chem.FastFindRings(mol)) before "
            "computing descriptors, fingerprints, SMARTS matches, or 3D conformers."
        )
    if (
        exc_name in ("AtomValenceException", "KekulizeException")
        or "Explicit valence for atom" in msg
        or "Can't kekulize mol" in msg
    ):
        return (
            "\nHint: The edited molecule has an invalid valence or broken aromatic "
            "ring system. After RWMol edits, check formal charges/explicit hydrogens "
            "on heteroatoms (e.g. pyrrole [nH] vs pyridine n) and run "
            "aevom.sanitize_mol(mol) to inspect which atom failed."
        )
    return ""


def _timeout_handler(signum, frame):
    """Signal handler for execution timeout."""
    raise TimeoutError("Code execution timed out")


# Submodules of otherwise-allowed packages that reopen the file and network
# access the sandbox exists to prevent. Both ways in are closed: the import
# statement, in _guarded_import, and attribute traversal from the parent package,
# in _guarded_getattr. The second is not hypothetical -- sklearn resolves
# `sklearn.datasets` lazily on attribute access, so blocking only the import
# would leave fetch_openml() one dot away.
BLOCKED_SUBMODULES = {
    "sklearn": frozenset(
        {
            # fetch_openml() and friends download over HTTP; load_svmlight_file()
            # and dump_svmlight_file() read and write arbitrary paths.
            "datasets",
            # Vendored third-party packages, historically including joblib. What
            # is behind it changes between releases, so it is not worth auditing.
            "externals",
        }
    ),
    "biotite": frozenset(
        {
            # fetch() against RCSB, UniProt, Entrez and PubChem -- the network
            # access the sandbox exists to prevent. Structures reach sandbox code
            # through aevom.load_pdb() instead.
            "database",
            # Wrappers that launch external executables (DSSP, MUSCLE, BLAST).
            # Nothing here is installed in the image, but the point is that these
            # spawn processes, which is what the subprocess ban already forbids.
            "application",
        }
    ),
    "mdtraj": frozenset(
        {
            # Chemical-shift predictors that shell out to ShiftX2, PPM and
            # SPARTA+ (subprocess, os.system). None is installed, but spawning
            # processes is what the sandbox forbids. Re-exported at the top
            # level, so the function names are blocked as well as the module.
            # This also takes the pure-Python J3 couplings in mdtraj.nmr.
            "nmr",
            "chemical_shifts_ppm",
            "chemical_shifts_shiftx2",
            "chemical_shifts_spartaplus",
            "compute_chemical_shifts",
        }
    ),
}

_BLOCKED_MODULE_NAMES = frozenset(
    f"{package}.{module}"
    for package, modules in BLOCKED_SUBMODULES.items()
    for module in modules
)

_BLOCKED_MODULE_MESSAGE = (
    "Import of '{name}' is not allowed in sandbox because it can read files, "
    "fetch over the network, or launch external programs. Use the aevom client "
    "for data access; the rest of the package is available for analysis."
)


def _guarded_import(name, globalz=None, localz=None, fromlist=(), level=0):
    """Restricted import that only allows whitelisted modules."""
    ALLOWED_MODULES = {
        # Standard library - safe subset
        "math",
        "statistics",
        "collections",
        "itertools",
        "functools",
        "operator",
        "json",
        "re",
        "copy",
        "decimal",
        "fractions",
        "io",  # StringIO for BioPython PDB parsing
        "warnings",
        "typing",
        "dataclasses",
        # Reading back a results table is the commonest thing sandbox code does
        # after an oracle call, and both of these were absent while the
        # reference agent this is measured against has them. A run lost calls
        # to `ImportError: Import of 'csv' is not allowed in sandbox` while
        # hand-splitting the very CSV an oracle had just handed it.
        "csv",
        # Scientific computing
        "numpy",
        # Ranking a few hundred analogues on a weighted sum of eight columns is
        # what this sandbox is for, and pandas is already in the image. Note
        # that, as with numpy's own file readers, an attribute like
        # pandas.read_csv can still name a path or a URL; what stops that
        # reaching anything is the container's network policy rather than this
        # list, which only governs what can be imported.
        "pandas",
        "scipy",
        "scipy.spatial",
        "scipy.spatial.distance",
        "scipy.stats",
        "scipy.optimize",
        "scipy.linalg",
        # BioPython for PDB parsing
        "Bio",
        "Bio.PDB",
        "Bio.PDB.PDBParser",
        "Bio.PDB.NeighborSearch",
        "Bio.PDB.Selection",
        "Bio.PDB.Polypeptide",
        "Bio.PDB.vectors",
        # Chemistry (RDKit submodules)
        # Note that "rdkit" alone admits the whole package, since the check
        # below matches on module prefixes. The submodules are listed for
        # discoverability, not because they would otherwise be blocked.
        "rdkit",
        "rdkit.Chem",
        "rdkit.Chem.AllChem",
        "rdkit.Chem.Descriptors",
        "rdkit.Chem.rdMolDescriptors",
        "rdkit.Chem.Lipinski",
        "rdkit.Chem.Crippen",
        "rdkit.Chem.MolSurf",
        "rdkit.Chem.Scaffolds.MurckoScaffold",
        "rdkit.Chem.rdFMCS",
        "rdkit.Chem.FilterCatalog",
        "rdkit.Chem.ChemicalFeatures",
        "rdkit.Chem.BRICS",
        "rdkit.DataStructs",
        # File-format conversion and forcefield work: OBConversion, OBMol,
        # AddHydrogens, Gasteiger charges. Reached as `from openbabel import
        # openbabel` or `pybel`. Read and write through ReadString/WriteString --
        # the path-based calls have nothing to point at in the sandbox.
        "openbabel",
        # Structure parsing, superimposition, SASA and secondary structure over
        # AtomArrays. See BLOCKED_SUBMODULES for the network and subprocess parts
        # that stay out.
        "biotite",
        # Clustering, dimensionality reduction and regression over molecular
        # descriptors. See BLOCKED_MODULES for the parts that stay out.
        "sklearn",
        # MD trajectory analysis over what aevom.load_trajectory() returns:
        # RDF, RMSD, RMSF, DSSP, H-bonds, with triclinic periodic boxes. See
        # BLOCKED_SUBMODULES for the external-program wrappers that stay out.
        # md.load_pdb() also accepts a URL; as with pandas.read_csv, what stops
        # that reaching anything is the container's network policy.
        "mdtraj",
        # Plots, rendered off-screen (MPLBACKEND=Agg) and shown in the chat
        # with aevom.show_figure(fig).
        "matplotlib",
        "matplotlib.pyplot",
        # SAFE fragment notation (safe.encode / safe.decode). Installed with a
        # lazy __init__ in the RDKit base image, so safe.tokenizer and friends
        # raise ImportError rather than dragging in torch.
        "safe",
        # Sandbox-specific modules (registered in sys.modules at runtime)
        "aevom",
    }

    if name == "pubchempy" or name.startswith("pubchempy."):
        raise ImportError(
            "Import of 'pubchempy' is not allowed in the zero-egress sandbox. "
            "Use aevom.search_pubchem(name), aevom.get_pubchem_properties(cid), "
            "or aevom.download_pubchem_sdf(cid) instead."
        )
    
    # Checked before the prefix match below, which would otherwise admit these
    # along with their parent package.
    if name in _BLOCKED_MODULE_NAMES or any(
        name.startswith(f"{blocked}.") for blocked in _BLOCKED_MODULE_NAMES
    ):
        raise ImportError(_BLOCKED_MODULE_MESSAGE.format(name=name))

    # `from sklearn import datasets` asks to import "sklearn" and pulls the
    # submodule out of the fromlist, so the name check above never sees it.
    blocked_here = BLOCKED_SUBMODULES.get(name, frozenset())
    for requested in fromlist or ():
        if requested in blocked_here:
            raise ImportError(
                _BLOCKED_MODULE_MESSAGE.format(name=f"{name}.{requested}")
            )

    # datamol is reachable as a re-export even though it is not whitelisted:
    # `safe.converter` holds a module-level `dm`, so `from safe.converter import
    # dm` would hand the sandbox datamol's fsspec-backed IO -- dm.read_csv() and
    # dm.to_sdf() take URLs and filesystem paths, which is exactly what the
    # `open(` and `socket.` guards exist to prevent. Blocked here rather than in
    # validate_code because the pattern list cannot see through an alias.
    if "dm" in (fromlist or ()):
        raise ImportError(
            "Importing 'dm' (datamol) is not allowed in sandbox. Use rdkit.Chem "
            "for molecule handling, or the aevom client for file and network access."
        )

    if name == "Bio.PDB.Polypeptide" and "three_to_one" in (fromlist or ()):
        raise ImportError(
            "BioPython >=1.80 removed Bio.PDB.Polypeptide.three_to_one. "
            "Use aevom.three_to_one(resname) or Bio.SeqUtils.seq1(resname) instead."
        )

    # A subset, not the real module: inspect.currentframe() and friends reach
    # frame globals, and getmembers() returns attributes the getattr guard
    # would refuse.
    if name == "inspect":
        return _INSPECT_MODULE

    # C extensions such as RDKit's Boost.Python bindings call
    # PyImport_ImportModule("builtins") (which CPython dispatches with
    # fromlist=[]) inside instance_setattr to look up `property`. User code
    # cannot import `builtins` (`validate_code` forbids the token and Python
    # bytecode passes fromlist=None or a tuple).
    if name == "builtins" and isinstance(fromlist, list):
        return _SAFE_BUILTINS_MODULE

    # Check if the module or any parent module is allowed
    module_parts = name.split(".")
    for i in range(len(module_parts)):
        check_name = ".".join(module_parts[:i+1])
        if check_name in ALLOWED_MODULES:
            return __builtins__["__import__"](name, globalz, localz, fromlist, level)
    
    _FS_MODULES = {"os", "sys", "pathlib", "glob", "shutil", "subprocess"}
    if module_parts[0] in _FS_MODULES:
        raise ImportError(
            f"Import of '{name}' is not allowed in sandbox. Molecular data lives in "
            "Aevom storage, not on local disk -- use the pre-loaded `aevom` client "
            "(e.g. aevom.load_rdkit_mol('sdf_...'), aevom.load('pdb_...'), "
            "aevom.store_sdf(...)) instead."
        )

    raise ImportError(f"Import of '{name}' is not allowed in sandbox")


_MDTRAJ_LOADERS = frozenset({"load", "load_topology", "load_pdb", "load_xtc", "load_dcd", "iterload", "load_frame"})
_PANDAS_LOADERS = frozenset({"read_csv", "read_table"})
_STORED_REFERENCE = re.compile(r"[a-z][a-z0-9_]*_[0-9a-f]{8,}")
_MDTRAJ_LOADER_HINT = (
    "There are no files in the sandbox, so mdtraj.{name}() cannot read a stored reference or PDB text. "
    "Use aevom.load_trajectory(trajectory_refs=[...], topology_ref='pdb_...', selection=..., stride=...) "
    "for a trajectory, or aevom.load_topology('pdb_...') for a topology."
)
_PANDAS_LOADER_HINT = (
    "There are no files in the sandbox, so pandas.{name}() cannot open stored reference '{ref}' as a file path. "
    "Use aevom.load_df('{ref}') instead."
)


def _mdtraj_loader(name: str, loader):
    """mdtraj's file loaders, failing with directions when handed a stored reference or PDB text."""

    def guarded(filename, *args, **kwargs):
        names = filename if isinstance(filename, (list, tuple)) else [filename]
        if any(isinstance(n, str) and ("\n" in n or _STORED_REFERENCE.fullmatch(n)) for n in names):
            raise ValueError(_MDTRAJ_LOADER_HINT.format(name=name))
        return loader(filename, *args, **kwargs)

    guarded.__name__ = name
    guarded.__doc__ = loader.__doc__
    return guarded


def _pandas_loader(name: str, loader):
    """Wrap ``pandas.read_csv`` / ``read_table`` for sandboxed CSV text and refs.

    - Multi-line CSV/TSV text (e.g. ``pd.read_csv(aevom.load('csv_...'))``) is
      wrapped transparently in ``io.StringIO`` instead of failing with
      ``OSError: File name too long``.
    - A stored reference string (e.g. ``pd.read_csv('csv_abc12345')``) is
      resolved transparently through the active ``aevom`` client when present,
      or fails with an actionable hint pointing to ``aevom.load_df(...)``.
    """

    def _convert_target(target: Any) -> Any:
        if not isinstance(target, str):
            return target
        if "\n" in target or "\r" in target:
            return io.StringIO(target)
        stripped = target.strip()
        if _STORED_REFERENCE.fullmatch(stripped):
            aevom_client = sys.modules.get("aevom")
            if aevom_client is not None and hasattr(aevom_client, "load"):
                loaded = aevom_client.load(stripped)
                if isinstance(loaded, bytes):
                    loaded = loaded.decode("utf-8")
                if isinstance(loaded, str):
                    return io.StringIO(loaded)
            raise ValueError(_PANDAS_LOADER_HINT.format(name=name, ref=stripped))
        return target

    def guarded(*args, **kwargs):
        if args:
            args = (_convert_target(args[0]), *args[1:])
        elif "filepath_or_buffer" in kwargs:
            kwargs = dict(kwargs)
            kwargs["filepath_or_buffer"] = _convert_target(kwargs["filepath_or_buffer"])
        return loader(*args, **kwargs)

    guarded.__name__ = name
    guarded.__doc__ = loader.__doc__
    return guarded


def _guarded_getattr(obj, name, default=_MISSING):
    """Restricted getattr that prevents access to dangerous attributes.

    Takes the builtin's optional default, for ``getattr(obj, name, None)``; a
    forbidden name still raises rather than quietly returning the default.
    """
    # The attribute-traversal half of the datamol block above: `safe.converter.dm`
    # reaches the same IO surface without an import statement. Scoped to modules
    # so a user's own object may still have a `dm` attribute.
    if name == "dm" and isinstance(obj, types.ModuleType):
        raise SandboxError(
            "Access to 'dm' (datamol) is not allowed in sandbox. Use rdkit.Chem "
            "for molecule handling, or the aevom client for file and network access."
        )

    # The traversal half of the BLOCKED_SUBMODULES block. Scoped to the parent
    # package so an unrelated object may still have an attribute of that name.
    if isinstance(obj, types.ModuleType):
        package = getattr(obj, "__name__", "")
        if name in BLOCKED_SUBMODULES.get(package, frozenset()):
            raise SandboxError(
                _BLOCKED_MODULE_MESSAGE.format(name=f"{package}.{name}").replace(
                    "Import of", "Access to"
                )
            )

    FORBIDDEN_ATTRS = {
        "__class__",
        "__bases__",
        "__subclasses__",
        "__mro__",
        "__globals__",
        "__code__",
        "__closure__",
        "__func__",
        "__self__",
        "__dict__",
        "__delattr__",
        "__reduce__",
        "__reduce_ex__",
        "__getattribute__",
        "__setattr__",
    }
    
    if name.startswith("_") and name in FORBIDDEN_ATTRS:
        raise SandboxError(f"Access to '{name}' is not allowed")
    
    if (
        name in _MDTRAJ_LOADERS
        and isinstance(obj, types.ModuleType)
        and getattr(obj, "__name__", "") == "mdtraj"
    ):
        return _mdtraj_loader(name, getattr(obj, name))

    if (
        name in _PANDAS_LOADERS
        and isinstance(obj, types.ModuleType)
        and getattr(obj, "__name__", "") == "pandas"
    ):
        return _pandas_loader(name, getattr(obj, name))

    if default is _MISSING:
        return getattr(obj, name)
    return getattr(obj, name, default)


HELP_MAX_CHARS = 6000

SANDBOX_HELP = """\
Exploring in the sandbox:
  dir(x)                  names on an object or module (dir() for your own names)
  help(x)                 signature and documentation of a module, class or function
  inspect.signature(fn)   a function's parameters; inspect.getdoc(x) its docstring
  x.__doc__, x.__name__, x.__module__, fn.__annotations__ can be read
The aevom client documents its helpers: help(aevom), help(aevom.load).
"""

def _sandbox_help(obj=_MISSING):
    """help() for sandbox code: plain-text pydoc of an object, capped in length."""
    if obj is _MISSING:
        text = SANDBOX_HELP
    elif isinstance(obj, str):
        # pydoc resolves a string by importing it, which would sidestep the import whitelist.
        text = "help() here takes an object, not a name: e.g. help(aevom.load) or help(np.mean).\n"
    else:
        try:
            text = pydoc.render_doc(obj, title="%s", renderer=pydoc.plaintext)
        except Exception:
            name = getattr(obj, "__qualname__", None) or getattr(type(obj), "__name__", "object")
            try:
                signature = str(_inspect.signature(obj))
            except (TypeError, ValueError):
                signature = ""
            text = f"{name}{signature}\n\n{_inspect.getdoc(obj) or '(no documentation)'}\n"
    if len(text) > HELP_MAX_CHARS:
        text = text[:HELP_MAX_CHARS] + "\n... truncated; try help(x.member) or dir(x).\n"
    sys.stdout.write(text if text.endswith("\n") else text + "\n")


_INSPECT_SUBSET = {
    name: getattr(_inspect, name)
    for name in ("signature", "getdoc", "isclass", "isfunction", "ismethod", "ismodule", "isroutine", "isbuiltin")
}


def _make_inspect_module() -> types.ModuleType:
    """The sandbox's `inspect`: introspection that cannot reach frames or unguarded members."""
    module = types.ModuleType("inspect", "Sandbox subset of inspect: " + ", ".join(sorted(_INSPECT_SUBSET)) + ".")
    module.__dict__.update(_INSPECT_SUBSET)

    def __getattr__(name):
        raise AttributeError(
            f"inspect.{name} is not available in the sandbox; its inspect has only "
            f"{', '.join(sorted(_INSPECT_SUBSET))}. Use dir(x) and help(x) for the rest."
        )

    module.__getattr__ = __getattr__
    return module


_INSPECT_MODULE = _make_inspect_module()


def _make_safe_builtins_module() -> types.ModuleType:
    """Read-only builtins subset for C-extension internal imports (e.g. Boost.Python).

    Boost.Python's ``instance_setattr`` calls ``PyImport_ImportModule("builtins")``
    via the C API (passing ``fromlist=[]``) to look up ``property`` when setting
    attributes on RDKit parameter structs such as ``AllChem.ETKDGv3()``. Returning
    only the sandbox-safe builtins satisfies C-API descriptor checks while never
    exposing ``open``, ``eval``, ``exec``, ``compile``, ``__import__``, or frame
    introspection, and module writes/``__dict__`` access remain blocked by
    ``_write_guard`` and ``_guarded_getattr``.
    """
    module = types.ModuleType("builtins", "Sandbox-safe builtins subset.")
    module.__dict__.update(safe_builtins)
    module.__dict__.update(
        {
            "object": object,
            "type": type,
            "property": property,
            "staticmethod": staticmethod,
            "classmethod": classmethod,
            "super": super,
            "list": list,
            "dict": dict,
            "set": set,
            "frozenset": frozenset,
        }
    )
    return module


_SAFE_BUILTINS_MODULE = _make_safe_builtins_module()


class _StreamingPrintCollector(PrintCollector):
    """print() that writes straight through to the captured stdout.

    The stock collector holds print() output apart from stdout, so anything
    else that writes to stdout (help(), library warnings printed there) came
    out after every print(). It still records the text, for code that reads
    ``printed``.
    """

    def write(self, text):
        super().write(text)
        sys.stdout.write(text)


_WRITABLE_SCIENTIFIC_ROOTS = frozenset(
    {
        "rdkit",
        "biotite",
        "Bio",
        "scipy",
        "sklearn",
        "openbabel",
        "mdtraj",
        "matplotlib",
    }
)


def _is_numeric_container(obj) -> bool:
    """A NumPy array or a pandas frame, series, index, or indexer (pandas only if already imported)."""
    import numpy as np

    if isinstance(obj, np.ndarray):
        return True
    pandas = sys.modules.get("pandas")
    if pandas is None:
        return False
    if isinstance(obj, (pandas.DataFrame, pandas.Series, pandas.Index)):
        return True
    # Allow idiomatic DataFrame/Series indexers: df.loc[mask, col] = val, df.iloc[...], df.at[...], df.iat[...]
    if isinstance(
        obj,
        (
            types.ModuleType,
            type,
            types.FunctionType,
            types.MethodType,
            types.BuiltinFunctionType,
            types.BuiltinMethodType,
        ),
    ):
        return False
    return getattr(type(obj), "__module__", "") == "pandas.core.indexing"


def _is_writable_scientific_object(obj) -> bool:
    """True for mutable data/parameter instances from whitelisted scientific libraries.

    Allows standard idioms like ``params = AllChem.ETKDGv3(); params.randomSeed = 42``
    or ``atoms.chain_id = ...`` on ``biotite.structure.AtomArray`` while keeping
    modules, classes, functions, builtins, and the ``aevom`` client read-only.
    """
    if isinstance(
        obj,
        (
            types.ModuleType,
            type,
            types.FunctionType,
            types.MethodType,
            types.BuiltinFunctionType,
            types.BuiltinMethodType,
        ),
    ):
        return False
    mod_name = getattr(type(obj), "__module__", "") or ""
    root = mod_name.split(".", 1)[0]
    return root in _WRITABLE_SCIENTIFIC_ROOTS


def _write_guard(obj):
    """Guard function for write operations."""
    # Allow writing to standard containers
    if isinstance(obj, (list, dict, set)):
        return obj
    # Arrays and frames are data: `hist[mask] = 0` and `df["col"] = x` are how
    # analysis code is written, and refusing them sent the agent round in
    # circles rebuilding arrays it could not fill in.
    if _is_numeric_container(obj):
        return obj
    if _is_writable_scientific_object(obj):
        return obj
    cls = type(obj)
    type_label = (
        cls.__qualname__
        if cls.__module__ == "builtins"
        else f"{cls.__module__}.{cls.__qualname__}"
    )
    raise SandboxError(
        f"Write operations are restricted on '{type_label}' objects "
        "(attribute/item assignment is only allowed on dicts, lists, sets, "
        "NumPy/pandas containers, and scientific library instances)"
    )


def sanitize_code(code: str) -> str:
    """Strip markdown code fencing that LLMs sometimes include in tool calls.
    
    LLMs often generate code with markdown fencing like:
    ```python
    print("hello")
    ```
    
    This function removes the fencing so the code can be executed.
    
    Args:
        code: Python code string, possibly with markdown fencing.
        
    Returns:
        Clean Python code without markdown fencing.
    """
    if not code:
        return code
    
    lines = code.strip().split('\n')
    
    # Remove leading ```python or ``` (with optional language specifier)
    if lines and lines[0].strip().startswith('```'):
        lines = lines[1:]
    
    # Remove trailing ```
    if lines and lines[-1].strip() == '```':
        lines = lines[:-1]
    
    return '\n'.join(lines)


@dataclass
class SandboxContext:
    """Context for sandbox execution with data store access.
    
    Attributes:
        session_token: Token for authenticating with backend data store.
        backend_url: Base URL of the backend API.
        allowed_refs: Set of reference IDs this session can access.
    """
    session_token: str
    backend_url: str
    allowed_refs: set[str]
    
    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Optional["SandboxContext"]:
        """Create SandboxContext from a dict (e.g., from JSON request).
        
        Args:
            data: Dict with session_token, backend_url, and allowed_refs.
            
        Returns:
            SandboxContext or None if data is empty/invalid.
        """
        if not data:
            return None
        
        session_token = data.get("session_token")
        backend_url = data.get("backend_url")
        allowed_refs = data.get("allowed_refs", [])
        
        if not session_token or not backend_url:
            return None
        
        return cls(
            session_token=session_token,
            backend_url=backend_url,
            allowed_refs=set(allowed_refs),
        )


def create_sandbox_globals(
    context: dict[str, Any] | None = None,
    sandbox_context: SandboxContext | None = None,
) -> dict[str, Any]:
    """Create the globals dict for sandboxed execution.
    
    Args:
        context: Additional context variables to inject (e.g., selection data).
        sandbox_context: Optional sandbox context for data store access.
        
    Returns:
        Globals dict with safe builtins and allowed modules.
    """
    # Start with safe builtins
    sandbox_globals = {
        "__builtins__": {
            **safe_builtins,
            "__import__": _guarded_import,
            # Note: print is handled via _print_ which uses PrintCollector
            "len": len,
            "range": range,
            "enumerate": enumerate,
            "zip": zip,
            "map": map,
            "filter": filter,
            "sorted": sorted,
            "reversed": reversed,
            "sum": sum,
            "min": min,
            "max": max,
            "abs": abs,
            "round": round,
            "pow": pow,
            "divmod": divmod,
            "all": all,
            "any": any,
            "list": list,
            "dict": dict,
            "set": set,
            "tuple": tuple,
            "str": str,
            "int": int,
            "float": float,
            "bool": bool,
            "type": type,
            "isinstance": isinstance,
            "hasattr": hasattr,
            "getattr": _guarded_getattr,
            "dir": dir,  # Safe: only returns list of attribute names
            "help": _sandbox_help,
            "format": format,
            "repr": repr,
            "next": next,
            "iter": iter,
            "frozenset": frozenset,
            "bin": bin,
            "ascii": ascii,
            "object": object,
            "super": super,
            "classmethod": classmethod,
            "staticmethod": staticmethod,
            "property": property,
            "bytearray": bytearray,
            "memoryview": memoryview,
            "slice": slice,
            "__metaclass__": type,
        },
        "_getattr_": _guarded_getattr,
        "_getitem_": default_guarded_getitem,
        "_getiter_": iter,
        # The two guards are not interchangeable: the iter_ variant is a
        # generator that unpacks each element of an iterable, for `for a, b in x`.
        # Using it for plain `a, b = x` unpacks the elements of x instead of x
        # itself, so `a, b = ('x', 1.0)` dies on "'float' object is not iterable".
        "_iter_unpack_sequence_": guarded_iter_unpack_sequence,
        "_unpack_sequence_": guarded_unpack_sequence,
        "_write_": _write_guard,
        "_augassign_sub_": _augassign_sub,
        # Print support - RestrictedPython transforms print() to use _print_(),
        # instantiated per scope as _print; ours writes through to stdout.
        "_print_": _StreamingPrintCollector,
        "__name__": "__sandbox__",
    }
    
    # Pre-import commonly used modules so they're available
    try:
        import numpy as np
        import math
        sandbox_globals["np"] = np
        sandbox_globals["numpy"] = np
        sandbox_globals["math"] = math
    except ImportError:
        pass
    
    # Pre-load RDKit Fragment patterns (they require calling _LoadPatterns which sandbox blocks)
    try:
        from rdkit.Chem import Fragments
        Fragments._LoadPatterns()
    except Exception:
        pass  # Silently ignore if RDKit data files not available
    
    # Create and inject the aevom client if sandbox context is provided
    if sandbox_context:
        aevom_client = create_client(
            session_token=sandbox_context.session_token,
            backend_url=sandbox_context.backend_url,
            allowed_refs=sandbox_context.allowed_refs,
        )
        sandbox_globals["aevom"] = aevom_client
        sys.modules["aevom"] = aevom_client  # Enable: import aevom
    
    # Add context variables
    if context:
        sandbox_globals.update(context)
        # The injected selection gets the same residue helpers as one loaded
        # with aevom.load_selection(); it is still a dict in every other way.
        if isinstance(sandbox_globals.get("selection"), dict):
            from .aevom_client import Selection

            sandbox_globals["selection"] = Selection(sandbox_globals["selection"])
    
    return sandbox_globals


# Bare builtin calls that are dangerous. An *attribute* of the same name is
# fine and common (``re.compile(...)``, ``np.load(...)``, ``obj.open()``), so
# these only trip when called as a bare name -- i.e. not preceded by a dot.
_FORBIDDEN_BARE_CALLS = frozenset({
    "exec", "eval", "compile", "open", "file", "__import__",
    "globals", "locals", "vars", "setattr", "delattr",
})
_INTROSPECTION_HINT = (
    ". To explore, use dir(obj) to list names and help(obj) to read about them "
    "(dir() lists your own variables)."
)
# Identifiers for dangerous modules. RestrictedPython already blocks importing
# them; this is a second, precise line that also rejects them as an aliased
# attribute base. Matched as a whole token and only when not itself an
# attribute, so ``mysocket``, ``unpickle`` and ``df.socket`` do not trip it.
_FORBIDDEN_NAMES = frozenset({
    "subprocess", "socket", "pickle", "marshal", "shelve", "pty",
    "commands", "builtins",
})
# Dangerous attribute accesses keyed by their base identifier (``os.system``).
_FORBIDDEN_ATTRS = {"os": frozenset({"system", "popen"})}


def validate_code(code: str) -> tuple[bool, str | None]:
    """Validate code for obvious security issues before compilation.

    The real sandboxing is done by RestrictedPython -- guarded builtins,
    guarded ``getattr``/``getitem``, and a whitelisted import hook. This is a
    fast, friendly pre-check that rejects the most obvious escape attempts with
    a clear message instead of a downstream ``NameError``.

    It scans *tokens*, not raw text. The previous implementation did a
    case-folded substring search, which flagged legitimate code: ``file(``
    matched identifiers like ``structure_file(``, ``compile(`` matched
    ``re.compile(``, and every pattern matched inside strings and comments. A
    dangerous name inside a string, a comment, or embedded in a longer
    identifier is not a call to the dangerous thing, so token-level matching
    removes that whole class of false positives while keeping the same intent.

    Args:
        code: Python code string to validate.

    Returns:
        Tuple of (is_valid, error_message).
    """
    try:
        tokens = [
            t for t in tokenize.generate_tokens(io.StringIO(code).readline)
            if t.type in (tokenize.NAME, tokenize.OP)
        ]
    except (tokenize.TokenError, IndentationError, SyntaxError):
        tokens = None  # malformed input -- let ast.parse below produce the error

    if tokens is not None:
        for i, tok in enumerate(tokens):
            if tok.type != tokenize.NAME:
                continue
            name = tok.string
            prev = tokens[i - 1].string if i > 0 else ""
            nxt = tokens[i + 1].string if i + 1 < len(tokens) else ""
            if prev == ".":
                continue  # an attribute access, not a bare name -- allowed
            if name in _FORBIDDEN_NAMES:
                return False, f"Potentially dangerous name detected: {name}"
            if name in _FORBIDDEN_BARE_CALLS and nxt == "(":
                if name in ("vars", "globals", "locals"):
                    hint = _INTROSPECTION_HINT
                elif name == "open":
                    hint = (
                        ". Molecular files live in Aevom storage, not on local disk -- "
                        "use aevom.load_rdkit_mol('sdf_...'), aevom.load('pdb_...'), "
                        "or aevom.load_df('csv_...') instead"
                    )
                else:
                    hint = ""
                return False, f"Potentially dangerous call detected: {name}(){hint}"
            if name in _FORBIDDEN_ATTRS and nxt == ".":
                attr = tokens[i + 2].string if i + 2 < len(tokens) else ""
                if attr in _FORBIDDEN_ATTRS[name]:
                    return False, f"Potentially dangerous call detected: {name}.{attr}"

    # Try to parse as valid Python
    try:
        ast.parse(code)
    except SyntaxError as e:
        return False, f"Syntax error: {e}"

    return True, None


# Depth cap for _json_safe: guards against a pathological nested structure
# recursing without bound. Anything past this depth is repr()'d as-is rather
# than walked further.
_JSON_SAFE_MAX_DEPTH = 6


def _json_safe(value: Any, _depth: int = 0) -> Any:
    """Coerce a sandboxed ``result`` into something JSON-serializable.

    User code can assign anything to ``result`` -- a numpy scalar, an
    ndarray, an RDKit ``Mol``, a biotite ``AtomArray``, a set. Those reach
    ``ExecuteResponse.result`` in ``main.py`` unsanitized, and FastAPI/
    Pydantic only knows how to serialize JSON-native types, so a value like
    ``numpy.int64`` crashed the *response* with an unhandled 500 -- after the
    code had already executed successfully. Sanitizing once here, at the
    point ``result`` is captured, means every caller of ``execute_code``
    (the HTTP layer and direct callers such as tests) gets a safe value.

    Duck-typed rather than ``import numpy`` + ``isinstance``: a 0-d
    array-like with ``.item()``/``.dtype``/``.shape == ()`` is a scalar; an
    array-like with ``.tolist()``/``.shape`` is an array. This covers numpy
    (the sandbox's numeric library) without adding a hard dependency edge,
    and incidentally degrades gracefully for most other array libraries too.
    """
    # Exact type, not isinstance: numpy.float64 is a genuine subclass of
    # Python float (though numpy.int64/bool_ are not), so isinstance would
    # let a numpy.float64 pass through unconverted here and it would still
    # fail Pydantic's serializer downstream. Only real, plain Python scalars
    # short-circuit; everything else -- including numpy.float64 -- falls
    # through to the scalar-unwrap branch below.
    if value is None or type(value) in (bool, int, float, str):
        return value

    if _depth >= _JSON_SAFE_MAX_DEPTH:
        try:
            return repr(value)
        except Exception:
            return f"<unrepresentable {type(value).__name__}>"

    # 0-d array-like (numpy scalar, e.g. numpy.int64/float64/bool_).
    if (
        hasattr(value, "item")
        and callable(value.item)
        and hasattr(value, "dtype")
        and getattr(value, "shape", None) == ()
    ):
        try:
            return _json_safe(value.item(), _depth + 1)
        except Exception:
            pass

    # Array-like (numpy ndarray and similar).
    if hasattr(value, "tolist") and callable(value.tolist) and hasattr(value, "shape"):
        try:
            return _json_safe(value.tolist(), _depth + 1)
        except Exception:
            pass

    if isinstance(value, dict):
        return {str(k): _json_safe(v, _depth + 1) for k, v in value.items()}

    if isinstance(value, (list, tuple, set, frozenset)):
        return [_json_safe(v, _depth + 1) for v in value]

    # Last resort: an opaque object (RDKit Mol, Bio.PDB Structure, a custom
    # class) becomes its string form rather than crashing the response, so
    # the call still succeeds and the model sees something usable.
    try:
        return str(value)
    except Exception:
        return f"<unrepresentable {type(value).__name__}>"


def execute_code(
    code: str,
    context: dict[str, Any] | None = None,
    timeout_seconds: int = 10,
    sandbox_context: SandboxContext | None = None,
) -> dict[str, Any]:
    """Execute Python code in a sandboxed environment.
    
    Args:
        code: Python code to execute.
        context: Variables to inject into the execution context.
        timeout_seconds: Maximum execution time in seconds.
        sandbox_context: Optional context for data store access (aevom client).
        
    Returns:
        Dict with 'success', 'output', 'error', and 'result' fields.
    """
    # Sanitize code to remove markdown fencing that LLMs sometimes include
    code = sanitize_code(code)
    
    # Validate code first
    is_valid, error_msg = validate_code(code)
    if not is_valid:
        return {
            "success": False,
            "output": "",
            "error": error_msg,
            "result": None,
        }
    
    # Compile with RestrictedPython using our custom transformer
    # The ScientificComputingTransformer relaxes restrictions that are overly
    # burdensome for scientific computing (+=, nonlocal, *args/**kwargs)
    # while maintaining security-critical guards
    try:
        byte_code = compile_restricted(
            code,
            filename="<sandbox>",
            mode="exec",
            policy=ScientificComputingTransformer,
        )
        
        # byte_code is a Python code object if compilation succeeded
        if byte_code is None:
            return {
                "success": False,
                "output": "",
                "error": "Compilation failed: RestrictedPython returned None",
                "result": None,
            }
    except SyntaxError as e:
        return {
            "success": False,
            "output": "",
            "error": f"Syntax error: {e}",
            "result": None,
        }
    except Exception as e:
        return {
            "success": False,
            "output": "",
            "error": f"Compilation failed: {e}",
            "result": None,
        }
    
    # Create sandbox environment with optional aevom client.
    #
    # One namespace, not two. Passing separate globals and locals makes the
    # module body behave like a class body: top-level assignments land in
    # locals, but comprehensions, lambdas and def bodies open a new scope that
    # skips it and resolves against globals only. Snippets like
    #
    #     pat = Chem.MolFromSmarts("c1ccccc1")
    #     hits = [m for m in mols if m.HasSubstructMatch(pat)]
    #
    # then die on "NameError: name 'pat' is not defined", which is baffling to
    # anyone writing ordinary Python. Sharing one mapping restores module
    # semantics.
    prev_aevom = sys.modules.get("aevom")
    namespace = create_sandbox_globals(context, sandbox_context)
    
    # Capture stdout/stderr
    stdout_capture = io.StringIO()
    stderr_capture = io.StringIO()
    
    # Set up timeout (Unix only)
    old_handler = None
    if hasattr(signal, "SIGALRM"):
        old_handler = signal.signal(signal.SIGALRM, _timeout_handler)
        signal.alarm(timeout_seconds)
    
    try:
        with redirect_stdout(stdout_capture), redirect_stderr(stderr_capture):
            # byte_code is a code object, execute it directly
            exec(byte_code, namespace)
        
        # Get the last expression result if any. Sanitized so a numpy scalar,
        # ndarray, or other non-JSON-native object the sandbox's libraries can
        # produce doesn't crash response serialization -- see _json_safe.
        result = _json_safe(namespace.get("result", namespace.get("_", None)))

        # print() writes through to stdout (_StreamingPrintCollector), so the
        # captured stdout holds all output, in the order it was produced.
        return {
            "success": True,
            "output": stdout_capture.getvalue(),
            "error": stderr_capture.getvalue() or None,
            "result": result,
        }
        
    except TimeoutError:
        return {
            "success": False,
            "output": stdout_capture.getvalue(),
            "error": f"Execution timed out after {timeout_seconds} seconds",
            "result": None,
        }
    except SandboxError as e:
        return {
            "success": False,
            "output": stdout_capture.getvalue(),
            "error": f"Security violation: {e}",
            "result": None,
        }
    except Exception as e:
        hint = _rdkit_exception_hint(e)
        return {
            "success": False,
            "output": stdout_capture.getvalue(),
            "error": f"Execution error: {type(e).__name__}: {e}{hint}",
            "result": None,
        }
    finally:
        # Reset timeout
        if hasattr(signal, "SIGALRM"):
            signal.alarm(0)
            if old_handler:
                signal.signal(signal.SIGALRM, old_handler)
        # Keep sandbox_context's aevom client from leaking into subsequent calls.
        if sandbox_context is not None:
            if prev_aevom is None:
                sys.modules.pop("aevom", None)
            else:
                sys.modules["aevom"] = prev_aevom



