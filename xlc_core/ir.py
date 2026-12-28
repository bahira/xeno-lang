"""Shared typed Loop-IR & dependency analysis consumed by C99, WASM, CUDA, and WGSL backends."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

from .ast_nodes import (
    FAST1,
    FAST2,
    HEAP_FNS,
    JEWELS_FNS,
    MATH1,
    MATH2,
    MATH3,
    PACKED_FNS,
    SPEAR1,
    SPEAR2,
    STR_FNS,
    VIEW_FNS,
    WARP_FNS,
    Assign,
    Bin,
    Block,
    Break,
    Call,
    Continue,
    ExprStmt,
    Field,
    Fn,
    For,
    Ident,
    If,
    Index,
    Let,
    Node,
    Num,
    Program,
    Return,
    Type,
    Un,
    While,
    num_is_float,
)

PURE_BUILTINS = (
    MATH1 | MATH2 | MATH3 | SPEAR1 | SPEAR2 | FAST1 | FAST2
    | PACKED_FNS | WARP_FNS
    | {
        "min", "max", "select", "bits_f32", "from_bits_f32", "lcg_next", "popcount",
        "ternlog_u32", "cert_eval",
        "add_m61", "sub_m61", "mul_m61",
        "valuation_rbf_ucut", "valuation_rbf_keep_f32",
    }
)

IMPURE_BUILTINS = STR_FNS | HEAP_FNS | {"print", "newline"}


@dataclass
class IRLoopInfo:
    kind: str  # "elementwise_1d" | "elementwise_2d" | "reduction" | "serial"
    loop: For
    inner_loop: Optional[For] = None
    acc: Optional[str] = None
    op: Optional[str] = None
    acc_type: Optional[Type] = None
    reason: str = ""
    written_arrays: set[str] = field(default_factory=set)
    read_arrays: set[str] = field(default_factory=set)


@dataclass
class IRFnInfo:
    name: str
    fn: Fn
    is_pure: bool
    writes_params: bool
    loops: list[IRLoopInfo] = field(default_factory=list)


@dataclass
class IRModule:
    fns: dict[str, IRFnInfo]
    pure_builtins: set[str]


def _children(n: Any) -> list[Any]:
    out: list[Any] = []
    if not isinstance(n, Node):
        return out
    for k, v in vars(n).items():
        if k.startswith("_") or k in ("ty", "line", "col", "file"):
            continue
        if isinstance(v, Node):
            out.append(v)
        elif isinstance(v, list):
            for x in v:
                if isinstance(x, Node):
                    out.append(x)
    return out


def _names_in(e: Optional[Node]) -> set[str]:
    if e is None:
        return set()
    out: set[str] = set()
    stack: list[Any] = [e]
    while stack:
        n = stack.pop()
        if isinstance(n, Ident):
            out.add(n.name)
        stack.extend(_children(n))
    return out


def _expr_key(e: Optional[Node]) -> str:
    return repr(e)


def _stmts(b: Any) -> list[Node]:
    return b.stmts if hasattr(b, "stmts") else list(b)


def _reads_of(node: Node, name: str) -> list[tuple[Optional[list[Node]], str]]:
    """(index list or None for whole-array ref, key) for every read of array `name`."""
    out: list[tuple[Optional[list[Node]], str]] = []
    stack: list[Any] = [node]
    while stack:
        n = stack.pop()
        if isinstance(n, Index) and isinstance(n.base, Ident) and n.base.name == name:
            out.append((n.indices, _expr_key(n.indices)))
            stack.extend(n.indices)
            continue
        if isinstance(n, Ident) and n.name == name:
            out.append((None, ""))
            continue
        stack.extend(_children(n))
    return out


def _reads_of_excluding_write_targets(node: Node, name: str) -> list[tuple[Optional[list[Node]], str]]:
    """Reads of `name`, excluding the LHS target of assignments (while keeping index exprs)."""
    out: list[tuple[Optional[list[Node]], str]] = []

    def visit(n: Any) -> None:
        if isinstance(n, Assign):
            t = n.target
            if isinstance(t, Index):
                # Do NOT treat the assigned slot itself as a read; DO visit index exprs & compound RHS.
                for ix in t.indices:
                    visit(ix)
                if not (isinstance(t.base, Ident)):
                    visit(t.base)
                if n.op != "=":
                    if isinstance(t.base, Ident) and t.base.name == name:
                        out.append((t.indices, _expr_key(t.indices)))
            visit(n.expr)
            return
        if isinstance(n, Index) and isinstance(n.base, Ident) and n.base.name == name:
            out.append((n.indices, _expr_key(n.indices)))
            for ix in n.indices:
                visit(ix)
            return
        if isinstance(n, Ident) and n.name == name:
            out.append((None, ""))
            return
        for ch in _children(n):
            visit(ch)

    visit(node)
    return out


def _writes_of_arrays(block: Block) -> tuple[set[str], set[str]]:
    """Return (written_arrays, read_arrays) conservatively across a block."""
    written: set[str] = set()
    read: set[str] = set()

    def vexpr(e: Optional[Node]) -> None:
        if e is None:
            return
        if isinstance(e, Index) and isinstance(e.base, Ident):
            if e.base.ty is not None and e.base.ty.is_array:
                read.add(e.base.name)
            for ix in e.indices:
                vexpr(ix)
            return
        if isinstance(e, Ident) and e.ty is not None and e.ty.is_array:
            read.add(e.name)
            return
        for ch in _children(e):
            vexpr(ch)

    def vstmt(s: Node) -> None:
        if isinstance(s, Let):
            vexpr(s.expr)
        elif isinstance(s, Assign):
            if isinstance(s.target, Index) and isinstance(s.target.base, Ident):
                written.add(s.target.base.name)
                for ix in s.target.indices:
                    vexpr(ix)
                if s.op != "=":
                    read.add(s.target.base.name)
            elif isinstance(s.target, Field):
                cur: Node = s.target
                while isinstance(cur, (Field, Index)):
                    cur = cur.base
                if isinstance(cur, Ident) and cur.ty is not None and cur.ty.is_array:
                    written.add(cur.name)
            vexpr(s.expr)
        elif isinstance(s, For):
            vexpr(s.start)
            vexpr(s.end)
            for x in s.body.stmts:
                vstmt(x)
        elif isinstance(s, While):
            vexpr(s.cond)
            for x in s.body.stmts:
                vstmt(x)
        elif isinstance(s, If):
            vexpr(s.cond)
            for x in s.then.stmts:
                vstmt(x)
            if isinstance(s.otherwise, If):
                vstmt(s.otherwise)
            elif s.otherwise is not None:
                for x in s.otherwise.stmts:
                    vstmt(x)
        elif isinstance(s, Return):
            vexpr(s.expr)
        elif isinstance(s, ExprStmt):
            vexpr(s.expr)

    for st in block.stmts:
        vstmt(st)
    return written, read


class LoopAnalyzer:
    """Shared interprocedural purity and parallel-loop analyzer."""

    def __init__(self, prog: Program, ck: Any):
        self.prog = prog
        self.ck = ck
        self._user_fns: dict[str, Fn] = {
            d.name: d for d in prog.decls
            if isinstance(d, Fn) and not d.extern
        }
        self._write_cache: dict[str, bool] = {}

    def user_fn(self, name: str) -> Optional[Fn]:
        return self._user_fns.get(name)

    def _pos_const_int(self, e: Node) -> Optional[int]:
        if isinstance(e, Num) and not num_is_float(e.raw):
            v = int(e.raw, 0)
            return v if v > 0 else None
        if isinstance(e, Ident) and e.name in getattr(self.ck, "consts", {}):
            v = self.ck.consts[e.name]
            if isinstance(v, int) and not isinstance(v, bool) and v > 0:
                return v
        return None

    def _is_loop_invariant_scalar(self, e: Node, lv: str, mutated: set[str]) -> bool:
        if isinstance(e, Num):
            return not num_is_float(e.raw)
        if isinstance(e, Ident):
            return e.name != lv and e.name not in mutated
        if isinstance(e, Un) and e.op in ("+", "-"):
            return self._is_loop_invariant_scalar(e.expr, lv, mutated)
        if isinstance(e, Bin) and e.op in ("+", "-", "*"):
            return (
                self._is_loop_invariant_scalar(e.left, lv, mutated)
                and self._is_loop_invariant_scalar(e.right, lv, mutated)
            )
        return False

    def is_injective_index(self, ix: Node, lv: str, mutated: set[str]) -> bool:
        """True iff `ix` is provably affine-injective in loop variable `lv`."""
        if lv in mutated:
            return False
        if isinstance(ix, Ident):
            return ix.name == lv
        if isinstance(ix, Bin):
            if ix.op in ("+", "-"):
                l_has = lv in _names_in(ix.left)
                r_has = lv in _names_in(ix.right)
                if l_has and not r_has:
                    return (
                        self.is_injective_index(ix.left, lv, mutated)
                        and self._is_loop_invariant_scalar(ix.right, lv, mutated)
                    )
                if ix.op == "+" and r_has and not l_has:
                    return (
                        self.is_injective_index(ix.right, lv, mutated)
                        and self._is_loop_invariant_scalar(ix.left, lv, mutated)
                    )
                return False
            if ix.op == "*":
                l_pos = self._pos_const_int(ix.left)
                r_pos = self._pos_const_int(ix.right)
                if l_pos is not None:
                    return self.is_injective_index(ix.right, lv, mutated)
                if r_pos is not None:
                    return self.is_injective_index(ix.left, lv, mutated)
                return False
        return False

    def _is_affine_row_plus_col(
        self,
        ix: Node,
        lv: str,
        mutated: set[str],
        local_bounds: dict[str, Node],
    ) -> bool:
        """Match `lv * stride + col` or `col + lv * stride` when `0 <= col < stride`."""
        if not (isinstance(ix, Bin) and ix.op == "+"):
            return False
        for term_a, term_b in ((ix.left, ix.right), (ix.right, ix.left)):
            if not (isinstance(term_a, Bin) and term_a.op == "*"):
                continue
            for fac_lv, fac_st in ((term_a.left, term_a.right), (term_a.right, term_a.left)):
                if not (isinstance(fac_lv, Ident) and fac_lv.name == lv):
                    continue
                if lv in _names_in(fac_st) or lv in _names_in(term_b):
                    continue
                # Check term_b is bounded within [0, fac_st)
                if isinstance(term_b, Ident) and term_b.name in local_bounds:
                    end_e = local_bounds[term_b.name]
                    if _expr_key(end_e) == _expr_key(fac_st):
                        return True
                    ev = self._pos_const_int(end_e)
                    sv = self._pos_const_int(fac_st)
                    if ev is not None and sv is not None and ev <= sv:
                        return True
        return False

    def _index_list_disjoint_in(
        self,
        indices: list[Node],
        lv: str,
        mutated: set[str],
        local_bounds: dict[str, Node],
    ) -> bool:
        """True if distinct values of `lv` necessarily select disjoint elements."""
        for ix in indices:
            if self.is_injective_index(ix, lv, mutated):
                return True
        if len(indices) == 1:
            if self._is_affine_row_plus_col(indices[0], lv, mutated, local_bounds):
                return True
            # Also match `base + col` where `let base = lv * stride` (common in risk scorer / transformer!)
            # Handled via `local_exprs` substitution in caller.
        return False

    def fn_writes_params(self, fn: Fn, seen: Optional[set[str]] = None) -> bool:
        if seen is None and fn.name in self._write_cache:
            return self._write_cache[fn.name]
        seen = set() if seen is None else set(seen)
        if fn.name in seen:
            return True
        seen.add(fn.name)
        params = {p.name for p in fn.params}
        hit = [False]

        def visit_expr(e: Optional[Node]) -> None:
            if e is None:
                return
            if isinstance(e, Call):
                if e.name not in PURE_BUILTINS:
                    callee = self.user_fn(e.name)
                    if callee is None or self.fn_writes_params(callee, seen):
                        hit[0] = True
            for ch in _children(e):
                visit_expr(ch)

        def visit(s: Any) -> None:
            if isinstance(s, Let) and s.expr is not None:
                visit_expr(s.expr)
            elif isinstance(s, Assign):
                t = s.target
                cur: Node = t
                while isinstance(cur, (Index, Field)):
                    cur = cur.base
                if isinstance(cur, Ident) and cur.name in params:
                    hit[0] = True
                visit_expr(s.expr)
            elif isinstance(s, ExprStmt):
                visit_expr(s.expr)
            elif isinstance(s, Return) and s.expr is not None:
                visit_expr(s.expr)
            elif isinstance(s, Call):
                visit_expr(s)
            elif isinstance(s, (For, While)):
                for x in _stmts(s.body):
                    visit(x)
            elif isinstance(s, If):
                visit_expr(s.cond)
                for x in _stmts(s.then):
                    visit(x)
                if isinstance(s.otherwise, If):
                    visit(s.otherwise)
                elif s.otherwise:
                    for x in _stmts(s.otherwise):
                        visit(x)

        for st in _stmts(fn.body):
            visit(st)
        res = hit[0]
        if len(seen) == 1:
            self._write_cache[fn.name] = res
        return res

    def fn_written_param_indices(
        self, fn: Fn, seen: Optional[set[str]] = None
    ) -> Optional[set[int]]:
        """Indices of parameters mutated by `fn` (transitively), or None if unknown/impure."""
        if fn.extern:
            return None
        seen = set() if seen is None else set(seen)
        if fn.name in seen:
            return None
        seen.add(fn.name)
        param_pos = {p.name: i for i, p in enumerate(fn.params)}
        written: set[int] = set()
        impure = [False]

        def root_ident_name(node: Node) -> Optional[str]:
            cur: Node = node
            while isinstance(cur, (Index, Field)):
                cur = cur.base
            return cur.name if isinstance(cur, Ident) else None

        def visit_expr(e: Optional[Node]) -> None:
            if e is None or impure[0]:
                return
            if isinstance(e, Call):
                for a in e.args:
                    visit_expr(a)
                if e.name in PURE_BUILTINS:
                    return
                if e.name in IMPURE_BUILTINS:
                    impure[0] = True
                    return
                callee = self.user_fn(e.name)
                if callee is None:
                    impure[0] = True
                    return
                cw = self.fn_written_param_indices(callee, seen)
                if cw is None:
                    impure[0] = True
                    return
                for idx in cw:
                    if idx >= len(e.args):
                        impure[0] = True
                        return
                    rn = root_ident_name(e.args[idx])
                    if rn is not None and rn in param_pos:
                        written.add(param_pos[rn])
                return
            for ch in _children(e):
                visit_expr(ch)

        def visit(s: Any) -> None:
            if impure[0]:
                return
            if isinstance(s, Let):
                visit_expr(s.expr)
            elif isinstance(s, Assign):
                rn = root_ident_name(s.target)
                if rn is not None and rn in param_pos:
                    written.add(param_pos[rn])
                if isinstance(s.target, Index):
                    for ix in s.target.indices:
                        visit_expr(ix)
                visit_expr(s.expr)
            elif isinstance(s, ExprStmt):
                visit_expr(s.expr)
            elif isinstance(s, Return):
                visit_expr(s.expr)
            elif isinstance(s, Call):
                visit_expr(s)
            elif isinstance(s, For):
                visit_expr(s.start)
                visit_expr(s.end)
                for x in _stmts(s.body):
                    visit(x)
            elif isinstance(s, While):
                visit_expr(s.cond)
                for x in _stmts(s.body):
                    visit(x)
            elif isinstance(s, If):
                visit_expr(s.cond)
                for x in _stmts(s.then):
                    visit(x)
                if isinstance(s.otherwise, If):
                    visit(s.otherwise)
                elif s.otherwise:
                    for x in _stmts(s.otherwise):
                        visit(x)

        for st in _stmts(fn.body):
            visit(st)
        return None if impure[0] else written

    def call_is_pure(self, name: str) -> bool:
        if name in PURE_BUILTINS:
            return True
        if name in IMPURE_BUILTINS:
            return False
        fn = self.user_fn(name)
        if fn is None:
            return False
        return not self.fn_writes_params(fn)

    def _analyze_loop_deps(
        self, loop: For, private_arrays: Optional[set[str]] = None
    ) -> tuple[bool, dict[str, list[list[Node]]]]:
        """Return (has_dep_or_impure, non_local_writes) for `loop`."""
        lv = loop.var
        local: set[str] = set(private_arrays or ())
        mutated: set[str] = set()
        local_bounds: dict[str, Node] = {}
        local_exprs: dict[str, Node] = {}
        writes: dict[str, list[list[Node]]] = {}
        bad = [False]

        def resolve_expr(e: Node, depth: int = 0) -> Node:
            if depth > 4:
                return e
            if isinstance(e, Ident) and e.name in local_exprs:
                return resolve_expr(local_exprs[e.name], depth + 1)
            if isinstance(e, Bin):
                return Bin(e.op, resolve_expr(e.left, depth + 1), resolve_expr(e.right, depth + 1))
            return e

        def visit_stmt(s: Node) -> None:
            if isinstance(s, Let):
                local.add(s.name)
                if s.expr is not None:
                    local_exprs[s.name] = s.expr
                    check_calls(s.expr)
            elif isinstance(s, Assign):
                check_calls(s.expr)
                t = s.target
                if isinstance(t, Ident):
                    mutated.add(t.name)
                    local_exprs.pop(t.name, None)
                    if t.name not in local:
                        bad[0] = True
                elif isinstance(t, Index) and isinstance(t.base, Ident):
                    for ix in t.indices:
                        check_calls(ix)
                    if t.base.name not in local:
                        writes.setdefault(t.base.name, []).append(t.indices)
                else:
                    bad[0] = True
            elif isinstance(s, For):
                check_calls(s.start)
                check_calls(s.end)
                local_bounds[s.var] = s.end
                for x in s.body.stmts:
                    visit_stmt(x)
                local_bounds.pop(s.var, None)
            elif isinstance(s, While):
                bad[0] = True  # conservative
            elif isinstance(s, If):
                check_calls(s.cond)
                for x in s.then.stmts:
                    visit_stmt(x)
                if isinstance(s.otherwise, If):
                    visit_stmt(s.otherwise)
                elif s.otherwise is not None:
                    for x in s.otherwise.stmts:
                        visit_stmt(x)
            elif isinstance(s, ExprStmt):
                check_calls(s.expr)
            elif isinstance(s, (Return, Break, Continue)):
                if isinstance(s, Return):
                    bad[0] = True

        def check_calls(e: Optional[Node]) -> None:
            if e is None:
                return
            stack = [e]
            while stack:
                n = stack.pop()
                if isinstance(n, Call):
                    for a in n.args:
                        check_calls(a)
                    if n.name in PURE_BUILTINS:
                        continue
                    if n.name in IMPURE_BUILTINS:
                        bad[0] = True
                        continue
                    callee = self.user_fn(n.name)
                    if callee is None:
                        bad[0] = True
                        continue
                    widxs = self.fn_written_param_indices(callee)
                    if widxs is None:
                        bad[0] = True
                        continue
                    for idx in widxs:
                        if idx >= len(n.args):
                            bad[0] = True
                            continue
                        arg = n.args[idx]
                        if isinstance(arg, Index) and isinstance(arg.base, Ident):
                            if arg.base.name not in local:
                                writes.setdefault(arg.base.name, []).append(arg.indices)
                        elif isinstance(arg, Ident) and arg.name in local:
                            continue
                        else:
                            bad[0] = True
                    continue
                stack.extend(_children(n))

        for st in loop.body.stmts:
            visit_stmt(st)
        if bad[0]:
            return True, writes
        if not writes:
            return False, writes

        # Every write must be disjoint across distinct values of `lv`
        for name, ix_lists in writes.items():
            for ixs in ix_lists:
                res_ixs = [resolve_expr(ix) for ix in ixs]
                if not self._index_list_disjoint_in(res_ixs, lv, mutated, local_bounds):
                    return True, writes
            wkeys = {_expr_key([resolve_expr(ix) for ix in ixs]) for ixs in ix_lists}
            for rixs, _ in _reads_of_excluding_write_targets(loop.body, name):
                if rixs is None:
                    return True, writes
                res_r = [resolve_expr(ix) for ix in rixs]
                if _expr_key(res_r) not in wkeys:
                    # Still safe if the read targets the exact same disjoint slice (same injective dim!)
                    if not (
                        len(res_r) == len(ix_lists[0])
                        and len(res_r) >= 2
                        and self.is_injective_index(res_r[0], lv, mutated)
                        and _expr_key(res_r[0]) == _expr_key(resolve_expr(ix_lists[0][0]))
                    ):
                        return True, writes
        return False, writes

    def has_loop_carried_dep(
        self, loop: For, private_arrays: Optional[set[str]] = None
    ) -> bool:
        """Conservative check for cross-iteration RAW/WAW dependencies in a loop."""
        has_dep, _ = self._analyze_loop_deps(loop, private_arrays=private_arrays)
        return has_dep

    def is_parallel_safe_outer(
        self,
        s: For,
        outer_locals: set[str],
        private_arrays: Optional[set[str]] = None,
    ) -> bool:
        """Soundness check for parallel outer map loops (rejects RAW/WAW & impure calls)."""
        has_dep, writes = self._analyze_loop_deps(s, private_arrays=private_arrays)
        if has_dep or not writes:
            return False
        # Also ensure loop doesn't assign directly to an outer scalar variable
        return True


def analyze_module(prog: Program, ck: Any) -> IRModule:
    analyzer = LoopAnalyzer(prog, ck)
    fns: dict[str, IRFnInfo] = {}
    for d in prog.decls:
        if isinstance(d, Fn) and not d.extern and not d.generics:
            writes_p = analyzer.fn_writes_params(d)
            fns[d.name] = IRFnInfo(
                name=d.name,
                fn=d,
                is_pure=("pure" in d.attrs) or (not writes_p),
                writes_params=writes_p,
            )
    return IRModule(fns=fns, pure_builtins=set(PURE_BUILTINS))
