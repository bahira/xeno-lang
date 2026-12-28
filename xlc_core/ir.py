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

    def _const_int(self, e: Node) -> Optional[int]:
        if isinstance(e, Num) and not num_is_float(e.raw):
            return int(e.raw, 0)
        if isinstance(e, Un) and e.op in ("+", "-"):
            v = self._const_int(e.expr)
            if v is not None:
                return v if e.op == "+" else -v
        if isinstance(e, Ident) and e.name in getattr(self.ck, "consts", {}):
            v = self.ck.consts[e.name]
            if isinstance(v, int) and not isinstance(v, bool):
                return v
        if isinstance(e, Bin) and e.op in ("+", "-", "*"):
            lv = self._const_int(e.left)
            rv = self._const_int(e.right)
            if lv is not None and rv is not None:
                if e.op == "+":
                    return lv + rv
                if e.op == "-":
                    return lv - rv
                return lv * rv
        return None

    def _pos_const_int(self, e: Node) -> Optional[int]:
        v = self._const_int(e)
        return v if (v is not None and v > 0) else None

    def _is_zero_lit(self, e: Node) -> bool:
        return self._const_int(e) == 0

    def _is_unsigned_expr(self, e: Node) -> bool:
        v = self._const_int(e)
        if v is not None:
            return v >= 0
        ty = getattr(e, "ty", None)
        return ty is not None and ty.base in ("u8", "u16", "u32", "u64", "usize")

    def _outer_let_exprs(self, loop: For) -> dict[str, Node]:
        """Collect immutable scalar Let bindings dominating `loop` in its enclosing Fn."""
        cache = getattr(self, "_outer_expr_cache", None)
        if cache is None:
            cache = {}
            self._outer_expr_cache = cache
        key = id(loop)
        if key in cache:
            return cache[key]

        def collect_mutated(stmts: list[Node], out: set[str]) -> None:
            for st in stmts:
                if isinstance(st, Assign) and isinstance(st.target, Ident):
                    out.add(st.target.name)
                elif isinstance(st, (For, While)):
                    collect_mutated(_stmts(st.body), out)
                elif isinstance(st, If):
                    collect_mutated(_stmts(st.then), out)
                    if isinstance(st.otherwise, If):
                        collect_mutated([st.otherwise], out)
                    elif st.otherwise is not None:
                        collect_mutated(_stmts(st.otherwise), out)

        def is_pure_scalar_expr(e: Node) -> bool:
            stack: list[Any] = [e]
            while stack:
                n = stack.pop()
                if isinstance(n, (Index, Call)):
                    return False
                stack.extend(_children(n))
            return True

        def find_in_stmts(
            stmts: list[Node], cur: dict[str, Node], fn_mut: set[str]
        ) -> Optional[dict[str, Node]]:
            local_env = dict(cur)
            for st in stmts:
                if st is loop:
                    return local_env
                if isinstance(st, Let):
                    if (
                        st.expr is not None
                        and st.name not in fn_mut
                        and not (_names_in(st.expr) & fn_mut)
                        and is_pure_scalar_expr(st.expr)
                    ):
                        local_env[st.name] = st.expr
                elif isinstance(st, For):
                    res = find_in_stmts(_stmts(st.body), local_env, fn_mut)
                    if res is not None:
                        return res
                elif isinstance(st, While):
                    res = find_in_stmts(_stmts(st.body), local_env, fn_mut)
                    if res is not None:
                        return res
                elif isinstance(st, If):
                    res = find_in_stmts(_stmts(st.then), local_env, fn_mut)
                    if res is not None:
                        return res
                    if isinstance(st.otherwise, If):
                        res = find_in_stmts([st.otherwise], local_env, fn_mut)
                        if res is not None:
                            return res
                    elif st.otherwise is not None:
                        res = find_in_stmts(_stmts(st.otherwise), local_env, fn_mut)
                        if res is not None:
                            return res
            return None

        found: dict[str, Node] = {}
        for fn in self._user_fns.values():
            fn_mut: set[str] = set()
            collect_mutated(_stmts(fn.body), fn_mut)
            res = find_in_stmts(_stmts(fn.body), {}, fn_mut)
            if res is not None:
                found = res
                break
        cache[key] = found
        return found

    def _flatten_add_terms(self, e: Node, sign: int = 1) -> list[tuple[int, Node]]:
        if isinstance(e, Bin) and e.op == "+":
            return self._flatten_add_terms(e.left, sign) + self._flatten_add_terms(e.right, sign)
        if isinstance(e, Bin) and e.op == "-":
            return self._flatten_add_terms(e.left, sign) + self._flatten_add_terms(e.right, -sign)
        if isinstance(e, Un) and e.op == "+":
            return self._flatten_add_terms(e.expr, sign)
        if isinstance(e, Un) and e.op == "-":
            return self._flatten_add_terms(e.expr, -sign)
        return [(sign, e)]

    def _split_lv_and_rest(
        self, e: Node, lv: str, mutated: set[str]
    ) -> Optional[tuple[Optional[int], Optional[Node], int, list[tuple[int, Node]]]]:
        """Decompose `e` into `(const_coeff, sym_stride, const_offset, sym_terms)`."""
        if lv in mutated:
            return None
        terms = self._flatten_add_terms(e)
        lv_terms: list[tuple[int, Node]] = []
        other_terms: list[tuple[int, Node]] = []
        for sgn, t in terms:
            if lv in _names_in(t):
                lv_terms.append((sgn, t))
            else:
                other_terms.append((sgn, t))
        if not lv_terms:
            return None

        c_sum = 0
        all_const_mul = True
        for sgn, t in lv_terms:
            if isinstance(t, Ident) and t.name == lv:
                c_sum += sgn
            elif isinstance(t, Bin) and t.op == "*":
                if isinstance(t.left, Ident) and t.left.name == lv:
                    cv = self._const_int(t.right)
                    if cv is not None:
                        c_sum += sgn * cv
                    else:
                        all_const_mul = False
                        break
                elif isinstance(t.right, Ident) and t.right.name == lv:
                    cv = self._const_int(t.left)
                    if cv is not None:
                        c_sum += sgn * cv
                    else:
                        all_const_mul = False
                        break
                else:
                    all_const_mul = False
                    break
            else:
                all_const_mul = False
                break

        const_coeff: Optional[int] = None
        sym_stride: Optional[Node] = None
        if all_const_mul:
            if c_sum <= 0:
                return None
            const_coeff = c_sum
        elif len(lv_terms) == 1 and lv_terms[0][0] == 1:
            t = lv_terms[0][1]
            if not (isinstance(t, Bin) and t.op == "*"):
                return None
            if isinstance(t.left, Ident) and t.left.name == lv:
                stride = t.right
            elif isinstance(t.right, Ident) and t.right.name == lv:
                stride = t.left
            else:
                return None
            if (
                lv in _names_in(stride)
                or not self._is_loop_invariant_scalar(stride, lv, mutated)
                or not self._is_unsigned_expr(stride)
            ):
                return None
            sym_stride = stride
        else:
            return None

        const_off = 0
        sym_counts: dict[str, tuple[int, Node]] = {}
        for sgn, t in other_terms:
            cv = self._const_int(t)
            if cv is not None:
                const_off += sgn * cv
                continue
            tk = _expr_key(t)
            prev_c, prev_n = sym_counts.get(tk, (0, t))
            sym_counts[tk] = (prev_c + sgn, prev_n)
        sym_terms: list[tuple[int, Node]] = []
        for tk in sorted(sym_counts):
            cnt, node = sym_counts[tk]
            if cnt == 0:
                continue
            step = 1 if cnt > 0 else -1
            for _ in range(abs(cnt)):
                sym_terms.append((step, node))
        return const_coeff, sym_stride, const_off, sym_terms

    def _expr_le(self, a: Node, b: Node, outer_exprs: dict[str, Node]) -> bool:
        """Soundly prove `0 <= a <= b` for non-negative integer expressions."""
        if _expr_key(a) == _expr_key(b):
            return True
        ca = self._const_int(a)
        cb = self._const_int(b)
        if ca is not None and cb is not None and 0 <= ca <= cb:
            return True
        cand = outer_exprs.get(a.name, a) if isinstance(a, Ident) else a
        if isinstance(cand, Bin) and cand.op == "/":
            den = self._const_int(cand.right)
            if (
                den is not None
                and den >= 1
                and _expr_key(cand.left) == _expr_key(b)
                and self._is_unsigned_expr(cand.left)
            ):
                return True
        return False

    def _cond_implies_pos(self, cond: Node, target_key: str) -> bool:
        """True if boolean `cond` provably implies unsigned `target >= 1`."""
        if isinstance(cond, Bin) and cond.op == "&&":
            return self._cond_implies_pos(cond.left, target_key) or self._cond_implies_pos(cond.right, target_key)
        if not isinstance(cond, Bin):
            return False
        op, l, r = cond.op, cond.left, cond.right
        if op == "!=":
            for x, y in ((l, r), (r, l)):
                if self._is_zero_lit(y):
                    if _expr_key(x) == target_key:
                        return True
                    if isinstance(x, Bin) and x.op in ("&", "%") and _expr_key(x.left) == target_key:
                        kv = self._const_int(x.right)
                        if kv is not None and kv != 0:
                            return True
        if op == "==":
            for x, y in ((l, r), (r, l)):
                cv = self._const_int(y)
                if cv is not None and cv > 0:
                    if _expr_key(x) == target_key:
                        return True
                    if isinstance(x, Bin) and x.op in ("&", "%") and _expr_key(x.left) == target_key:
                        kv = self._const_int(x.right)
                        if kv is not None and kv != 0:
                            return True
        if op == ">":
            if self._is_zero_lit(r):
                if _expr_key(l) == target_key:
                    return True
                if isinstance(l, Bin) and l.op in ("&", "%") and _expr_key(l.left) == target_key:
                    kv = self._const_int(l.right)
                    if kv is not None and kv != 0:
                        return True
        if op == "<":
            if self._is_zero_lit(l) and _expr_key(r) == target_key:
                return True
        if op == ">=":
            cv = self._const_int(r)
            if cv is not None and cv >= 1 and _expr_key(l) == target_key:
                return True
        if op == "<=":
            cv = self._const_int(l)
            if cv is not None and cv >= 1 and _expr_key(r) == target_key:
                return True
        return False

    def _rem_in_stride(
        self,
        const_off: int,
        sym_terms: list[tuple[int, Node]],
        stride: Node,
        local_bounds: dict[str, tuple[Node, Node]],
        path_conds: list[Node],
        outer_exprs: dict[str, Node],
        mutated: set[str],
    ) -> bool:
        """Soundly prove `0 <= const_off + sum(sym_terms) < stride`."""
        c_stride = self._const_int(stride)
        if not sym_terms:
            return c_stride is not None and 0 <= const_off < c_stride
        # Case: single bounded inner loop var `v` with `0 <= v < end <= stride`
        if const_off == 0 and len(sym_terms) == 1 and sym_terms[0][0] == 1:
            v = sym_terms[0][1]
            if isinstance(v, Ident) and v.name in local_bounds and v.name not in mutated:
                st, en = local_bounds[v.name]
                if self._is_unsigned_expr(st) and self._expr_le(en, stride, outer_exprs):
                    return True
        # Case: `v + H` where `0 <= v < H` and `2 * H <= stride` (e.g. `half = hd / 2`)
        if const_off == 0 and len(sym_terms) == 2 and sym_terms[0][0] == 1 and sym_terms[1][0] == 1:
            t0, t1 = sym_terms[0][1], sym_terms[1][1]
            for v, h in ((t0, t1), (t1, t0)):
                if not (isinstance(v, Ident) and v.name in local_bounds and v.name not in mutated):
                    continue
                if isinstance(h, Ident) and (h.name in mutated or h.name in local_bounds):
                    continue
                st, en = local_bounds[v.name]
                if not (self._is_unsigned_expr(st) and self._is_unsigned_expr(h)):
                    continue
                if _expr_key(en) == _expr_key(h):
                    h_def = outer_exprs.get(h.name, h) if isinstance(h, Ident) else h
                    if isinstance(h_def, Bin) and h_def.op == "/":
                        den = self._const_int(h_def.right)
                        if (
                            den is not None
                            and den >= 2
                            and _expr_key(h_def.left) == _expr_key(stride)
                            and self._is_unsigned_expr(h_def.left)
                        ):
                            return True
                ce = self._const_int(en)
                ch = self._const_int(h)
                if ce is not None and ch is not None and c_stride is not None and 0 <= ce + ch <= c_stride:
                    return True
        # Case: `stride - c` with `1 <= c <= stride` (e.g. `hd - 1` under `if (hd & 1) != 0`)
        if len(sym_terms) == 1 and sym_terms[0][0] == 1 and _expr_key(sym_terms[0][1]) == _expr_key(stride) and const_off < 0:
            c = -const_off
            if c_stride is not None and c_stride >= c:
                return True
            if c == 1 and self._is_unsigned_expr(stride):
                sk = _expr_key(stride)
                if any(self._cond_implies_pos(cond, sk) for cond in path_conds):
                    return True
        return False

    def _accesses_affine_disjoint(
        self,
        loop: For,
        lv: str,
        mutated: set[str],
        local: set[str],
        inner_loop_vars: set[str],
        outer_exprs: dict[str, Node],
        write_recs: list[tuple[list[Node], dict[str, tuple[Node, Node]], list[Node]]],
        read_recs: list[tuple[list[Node], dict[str, tuple[Node, Node]], list[Node]]],
        wkeys: set[str],
    ) -> bool:
        """Soundly prove all writes (and any non-matching reads) to an array are disjoint across `lv`."""
        if not write_recs:
            return False
        ranks = {len(ixs) for ixs, _, _ in write_recs}
        if len(ranks) != 1 or next(iter(ranks)) < 1:
            return False
        rank = next(iter(ranks))
        # Reads whose exact index tuple matches a proved-disjoint write are automatically safe
        extra_reads: list[tuple[list[Node], dict[str, tuple[Node, Node]], list[Node]]] = []
        for rixs, rlb, rpc in read_recs:
            if len(rixs) != rank:
                return False
            if _expr_key(rixs) not in wkeys:
                extra_reads.append((rixs, rlb, rpc))

        all_recs = write_recs + extra_reads
        decomps: list[tuple[Optional[int], Optional[Node], int, list[tuple[int, Node]]]] = []
        for ixs, _, _ in all_recs:
            dec = self._split_lv_and_rest(ixs[0], lv, mutated)
            if dec is None:
                return False
            decomps.append(dec)

        first_cc, first_ss, _, _ = decomps[0]
        first_ss_key = _expr_key(first_ss) if first_ss is not None else None
        for cc, ss, _, _ in decomps[1:]:
            if cc != first_cc or (_expr_key(ss) if ss is not None else None) != first_ss_key:
                return False

        def is_outer_inv(node: Node) -> bool:
            names = _names_in(node)
            if names & (mutated | local | inner_loop_vars):
                return False
            return self._is_loop_invariant_scalar(node, lv, mutated)

        # Mode A: Constant stride `k * lv + base + c_j` with `k >= 2` and `max(c) - min(c) < k`
        if first_cc is not None and first_cc >= 2:
            sym0 = [(sgn, _expr_key(n)) for sgn, n in decomps[0][3]]
            if all(is_outer_inv(n) for _, n in decomps[0][3]) and all(
                [(sgn, _expr_key(n)) for sgn, n in d[3]] == sym0 for d in decomps[1:]
            ):
                offs = [d[2] for d in decomps]
                if max(offs) - min(offs) < first_cc:
                    return True

        # Mode B: Stride-S block partition `base + lv * S + rem_j` with `0 <= rem_j < S`
        stride_node: Optional[Node] = first_ss if first_ss is not None else (
            Num(str(first_cc)) if (first_cc is not None and first_cc >= 2) else None
        )
        if stride_node is not None:
            stride_key = _expr_key(stride_node)
            # Identify common strictly outer-invariant base terms shared by all accesses (never strip `stride_node`)
            def term_bag(sym_terms: list[tuple[int, Node]]) -> dict[tuple[int, str], int]:
                bag: dict[tuple[int, str], int] = {}
                for sgn, n in sym_terms:
                    k = (sgn, _expr_key(n))
                    bag[k] = bag.get(k, 0) + 1
                return bag

            common_bag = term_bag(decomps[0][3])
            for k in list(common_bag):
                # Never strip the stride itself or non-outer-invariant terms into base
                sample_node = next(n for sgn, n in decomps[0][3] if (sgn, _expr_key(n)) == k)
                if _expr_key(sample_node) == stride_key or not is_outer_inv(sample_node):
                    common_bag.pop(k, None)
            for d in decomps[1:]:
                db = term_bag(d[3])
                for k in list(common_bag):
                    common_bag[k] = min(common_bag[k], db.get(k, 0))
                    if common_bag[k] == 0:
                        common_bag.pop(k, None)

            all_ok = True
            for (_, _, const_off, sym_terms), (_, lb, pc) in zip(decomps, all_recs):
                rem_strip = dict(common_bag)
                rem_sym: list[tuple[int, Node]] = []
                for sgn, n in sym_terms:
                    k = (sgn, _expr_key(n))
                    if rem_strip.get(k, 0) > 0:
                        rem_strip[k] -= 1
                    else:
                        rem_sym.append((sgn, n))
                if not self._rem_in_stride(const_off, rem_sym, stride_node, lb, pc, outer_exprs, mutated):
                    all_ok = False
                    break
            if all_ok:
                return True

        # Mode C: Unit-stride half-split `base + lv` vs `base + lv + H` with `start == 0` and `end <= H`
        if first_cc == 1 and self._is_zero_lit(loop.start) and self._is_unsigned_expr(loop.end):
            # All symbolic terms must be strictly outer-invariant
            if not all(is_outer_inv(n) for d in decomps for _, n in d[3]):
                return False
            # Compute common outer-invariant base = min const_off + multiset intersection of sym_terms
            min_const = min(d[2] for d in decomps)
            base_bag: dict[tuple[int, str], int] = {}
            for sgn, n in decomps[0][3]:
                k = (sgn, _expr_key(n))
                base_bag[k] = base_bag.get(k, 0) + 1
            for d in decomps[1:]:
                db: dict[tuple[int, str], int] = {}
                for sgn, n in d[3]:
                    k = (sgn, _expr_key(n))
                    db[k] = db.get(k, 0) + 1
                for k in list(base_bag):
                    base_bag[k] = min(base_bag[k], db.get(k, 0))
                    if base_bag[k] == 0:
                        base_bag.pop(k, None)

            nonzero_shifts: dict[str, Node] = {}
            valid_half = True
            for _, _, const_off, sym_terms in decomps:
                dc = const_off - min_const
                rem_strip = dict(base_bag)
                rem_sym: list[tuple[int, Node]] = []
                for sgn, n in sym_terms:
                    k = (sgn, _expr_key(n))
                    if rem_strip.get(k, 0) > 0:
                        rem_strip[k] -= 1
                    else:
                        rem_sym.append((sgn, n))
                if dc == 0 and not rem_sym:
                    continue
                if dc == 0 and len(rem_sym) == 1 and rem_sym[0][0] == 1:
                    h_node = rem_sym[0][1]
                    if self._is_unsigned_expr(h_node) and self._expr_le(loop.end, h_node, outer_exprs):
                        nonzero_shifts[_expr_key(h_node)] = h_node
                        continue
                if dc > 0 and not rem_sym:
                    h_node = Num(str(dc))
                    if self._expr_le(loop.end, h_node, outer_exprs):
                        nonzero_shifts[f"__const_{dc}"] = h_node
                        continue
                valid_half = False
                break
            if valid_half and len(nonzero_shifts) <= 1:
                return True

        return False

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
        local_bounds: dict[str, tuple[Node, Node]],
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
                if isinstance(term_b, Ident) and term_b.name in local_bounds and term_b.name not in mutated:
                    _, end_e = local_bounds[term_b.name]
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
        local_bounds: dict[str, tuple[Node, Node]],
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
        inner_loop_vars: set[str] = set()
        local_bounds: dict[str, tuple[Node, Node]] = {}
        path_conds: list[Node] = []
        local_exprs: dict[str, Node] = {}
        writes: dict[str, list[list[Node]]] = {}
        write_meta: dict[str, list[tuple[list[Node], dict[str, tuple[Node, Node]], list[Node]]]] = {}
        bad = [False]

        def resolve_expr(e: Node, depth: int = 0) -> Node:
            if depth > 4:
                return e
            if isinstance(e, Ident) and e.name in local_exprs:
                return resolve_expr(local_exprs[e.name], depth + 1)
            if isinstance(e, Bin):
                nb = Bin(e.op, resolve_expr(e.left, depth + 1), resolve_expr(e.right, depth + 1))
                nb.ty = getattr(e, "ty", None)
                return nb
            if isinstance(e, Un):
                nu = Un(e.op, resolve_expr(e.expr, depth + 1))
                nu.ty = getattr(e, "ty", None)
                return nu
            return e

        def record_write(arr_name: str, indices: list[Node]) -> None:
            writes.setdefault(arr_name, []).append(indices)
            write_meta.setdefault(arr_name, []).append(
                (indices, dict(local_bounds), list(path_conds))
            )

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
                    dirty = {t.name}
                    changed = True
                    while changed:
                        changed = False
                        for k in list(local_exprs):
                            if k not in dirty and (_names_in(local_exprs[k]) & dirty):
                                dirty.add(k)
                                changed = True
                    for k in dirty:
                        local_exprs.pop(k, None)
                    if t.name not in local:
                        bad[0] = True
                elif isinstance(t, Index) and isinstance(t.base, Ident):
                    for ix in t.indices:
                        check_calls(ix)
                    if t.base.name not in local:
                        record_write(t.base.name, t.indices)
                else:
                    bad[0] = True
            elif isinstance(s, For):
                check_calls(s.start)
                check_calls(s.end)
                inner_loop_vars.add(s.var)
                prev_b = local_bounds.get(s.var)
                local_bounds[s.var] = (s.start, s.end)
                for x in s.body.stmts:
                    visit_stmt(x)
                if prev_b is None:
                    local_bounds.pop(s.var, None)
                else:
                    local_bounds[s.var] = prev_b
            elif isinstance(s, While):
                bad[0] = True  # conservative
            elif isinstance(s, If):
                check_calls(s.cond)
                path_conds.append(s.cond)
                for x in s.then.stmts:
                    visit_stmt(x)
                path_conds.pop()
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
                                record_write(arg.base.name, arg.indices)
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

        outer_exprs = self._outer_let_exprs(loop)

        # Every write must be disjoint across distinct values of `lv`
        for name, w_entries in write_meta.items():
            res_write_recs: list[tuple[list[Node], dict[str, tuple[Node, Node]], list[Node]]] = [
                ([resolve_expr(ix) for ix in ixs], lb, pc)
                for ixs, lb, pc in w_entries
            ]
            res_ix_lists = [ixs for ixs, _, _ in res_write_recs]
            wkeys = {_expr_key(res_ixs) for res_ixs in res_ix_lists}

            raw_reads = _reads_of_excluding_write_targets(loop.body, name)
            if any(rixs is None for rixs, _ in raw_reads):
                return True, writes
            res_read_recs: list[tuple[list[Node], dict[str, tuple[Node, Node]], list[Node]]] = [
                ([resolve_expr(ix) for ix in rixs], {}, [])
                for rixs, _ in raw_reads
                if rixs is not None
            ]

            if self._accesses_affine_disjoint(
                loop, lv, mutated, local, inner_loop_vars, outer_exprs,
                res_write_recs, res_read_recs, wkeys,
            ):
                continue

            for res_ixs, lb, _ in res_write_recs:
                if not self._index_list_disjoint_in(res_ixs, lv, mutated, lb):
                    return True, writes
            ranks = {len(res_ixs) for res_ixs in res_ix_lists}
            dim0_keys = {_expr_key(res_ixs[0]) for res_ixs in res_ix_lists if res_ixs}
            shared_inj_dim0 = (
                len(ranks) == 1
                and next(iter(ranks)) >= 2
                and len(dim0_keys) == 1
                and self.is_injective_index(res_ix_lists[0][0], lv, mutated)
            )
            if len(wkeys) > 1 and not shared_inj_dim0:
                return True, writes
            for res_r, _, _ in res_read_recs:
                if _expr_key(res_r) not in wkeys:
                    # Still safe if EVERY write and read share the exact same injective dim-0 expr
                    if not (
                        shared_inj_dim0
                        and len(res_r) == len(res_ix_lists[0])
                        and self.is_injective_index(res_r[0], lv, mutated)
                        and _expr_key(res_r[0]) == _expr_key(res_ix_lists[0][0])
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
