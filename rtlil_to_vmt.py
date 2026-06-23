#!/usr/bin/env python3
"""
rtlil_to_vmt.py

Conservative RTLIL -> VMT/SMT-LIB2 translator for flattened,
single-clock, bit-vector RTLIL.

Intended input:
  RTLIL emitted by a restricted Yosys flow such as:

    read_verilog -sv ...
    hierarchy -check -top top
    proc
    opt_clean
    opt_expr
    opt_clean
    memory_dff
    memory_collect
    flatten          # optional
    check
    write_rtlil design.il

Current limitations:
  - One selected module only. Defaults to first module if --module omitted.
  - Single-clock register cells, but clock identity is not semantically modeled.
  - Supports a small cell vocabulary.
  - No memories yet.
  - No latches, tri-states, X/Z semantics, multiple drivers, or comb loops.
  - Assumes canonical RTLIL from Yosys, not arbitrary hand-written RTLIL.
  - Emits bit-vector SMT only; 1-bit ports are emitted as (_ BitVec 1), not Bool.

Example:
  ./rtlil_to_vmt.py counter_controller.il -o counter_controller.vmt
"""

from __future__ import annotations

import argparse
import dataclasses
import re
import sys
from collections import defaultdict, deque
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Set


# -----------------------------
# Data model
# -----------------------------

@dataclasses.dataclass(frozen=True)
class SigBit:
    """A single RTLIL signal bit: either constant 0/1 or wire[index]."""
    wire: Optional[str] = None
    index: Optional[int] = None
    const: Optional[str] = None  # "0" or "1"

    def is_const(self) -> bool:
        return self.const is not None


@dataclasses.dataclass
class Wire:
    name: str
    width: int = 1
    offset: int = 0
    input_port: Optional[int] = None
    output_port: Optional[int] = None


@dataclasses.dataclass
class Cell:
    kind: str
    name: str
    params: Dict[str, str]
    conns: Dict[str, List[SigBit]]


@dataclasses.dataclass
class Module:
    name: str
    wires: Dict[str, Wire]
    cells: List[Cell]
    connects: List[Tuple[List[SigBit], List[SigBit]]]  # lhs, rhs


@dataclasses.dataclass
class Node:
    """A combinational definition."""
    name: str
    width: int
    expr: str
    deps: Set[str]


# -----------------------------
# Utilities
# -----------------------------

def die(msg: str) -> None:
    raise SystemExit(f"error: {msg}")


def smt_base_name(name: str) -> str:
    """Map an RTLIL identifier to content safe for an SMT quoted symbol."""
    if name.startswith("\\"):
        name = name[1:]
    # Backslash and vertical bar are not allowed inside SMT-LIB quoted
    # symbols. Use explicit encodings rather than silently dropping them.
    return name.replace("\\", "_backslash_").replace("|", "_pipe_")


def smt_name(name: str) -> str:
    """Return a safely quoted SMT identifier."""
    return f"|{smt_base_name(name)}|"


def smt_next_name(name: str) -> str:
    return f"|{smt_base_name(name)}$next|"


def smt_def_name(name: str) -> str:
    return f"|{smt_base_name(name)}$comb|"


def bv_sort(width: int) -> str:
    if width <= 0:
        die(f"bad bit-vector width {width}")
    return f"(_ BitVec {width})"


def bv_const(value: int, width: int) -> str:
    if width <= 0:
        die(f"bad bit-vector width {width}")
    mask = (1 << width) - 1
    value &= mask
    nhex = (width + 3) // 4
    if width % 4 == 0:
        return f"#x{value:0{nhex}x}"
    return f"#b{value:0{width}b}"


def bits_to_int(bits: List[SigBit]) -> Optional[int]:
    """Return integer if all bits are constants, little-endian."""
    val = 0
    for i, b in enumerate(bits):
        if not b.is_const():
            return None
        if b.const == "1":
            val |= (1 << i)
        elif b.const == "0":
            pass
        else:
            die(f"unsupported constant bit {b.const!r}")
    return val


def parse_int_token(tok: str) -> int:
    tok = tok.strip()
    if tok.startswith("'"):
        # RTLIL constants look like '0101 or 'x. Only 0/1 should reach here.
        s = tok[1:]
        if not re.fullmatch(r"[01]+", s):
            die(f"unsupported non-binary constant {tok}")
        return int(s, 2)
    if tok.startswith("0x"):
        return int(tok, 16)
    return int(tok, 10)


def parse_param_value(tok: str) -> str:
    return tok.strip()


def unescape_name(tok: str) -> str:
    return tok.strip()


# -----------------------------
# RTLIL lexer-ish signal parser
# -----------------------------

def tokenize_sigspec(s: str, wires: Dict[str, Wire]) -> List[str]:
    """
    Tokenize a simple RTLIL sigspec.
    Handles forms like:
      \\foo
      \\foo [3]
      { \\a [0] \\b [3:0] 4'1010 }
    """
    s = s.strip()
    atoms = []
    i = 0
    while i < len(s):
        c = s[i]
        if c.isspace():
            i += 1
        elif c in "{}":
            atoms.append(c)
            i += 1
        else:
            j = i
            while j < len(s) and (not s[j].isspace()) and s[j] not in "{}":
                j += 1
            atoms.append(s[i:j])
            i = j

    toks = []
    for atom in atoms:
        # Yosys-generated identifiers are opaque and may themselves contain
        # colons, brackets, and backslashes (for example $0\state[1:0]).
        # Resolve a complete declared name before considering bit-select syntax.
        if atom in wires or atom in "{}":
            toks.append(atom)
            continue

        # A select is normally whitespace-separated in RTLIL, but accepting a
        # compact form is cheap as long as the prefix is a declared wire.
        m = re.fullmatch(r"(.+?)(\[(\d+)(?::(\d+))?\])", atom)
        if m and m.group(1) in wires:
            toks.extend([m.group(1), "[", m.group(3)])
            if m.group(4) is not None:
                toks.extend([":", m.group(4)])
            toks.append("]")
            continue

        m = re.fullmatch(r"\[(\d+)(?::(\d+))?\]", atom)
        if m:
            toks.extend(["[", m.group(1)])
            if m.group(2) is not None:
                toks.extend([":", m.group(2)])
            toks.append("]")
            continue

        toks.append(atom)
    return toks


class SigParser:
    def __init__(self, toks: List[str], wires: Dict[str, Wire]):
        self.toks = toks
        self.i = 0
        self.wires = wires

    def peek(self) -> Optional[str]:
        return self.toks[self.i] if self.i < len(self.toks) else None

    def pop(self) -> str:
        if self.i >= len(self.toks):
            die("unexpected end of sigspec")
        t = self.toks[self.i]
        self.i += 1
        return t

    def parse(self) -> List[SigBit]:
        bits = self.parse_seq(stop=None)
        if self.peek() is not None:
            die(f"trailing tokens in sigspec: {self.toks[self.i:]}")
        return bits

    def parse_seq(self, stop: Optional[str]) -> List[SigBit]:
        bits: List[SigBit] = []
        while self.peek() is not None and self.peek() != stop:
            t = self.pop()
            if t == "{":
                inner = self.parse_seq(stop="}")
                if self.pop() != "}":
                    die("expected }")
                # RTLIL concat lists MSB-ish chunks first. Our bit lists are little-endian.
                # For { a b }, value bits are b low bits followed by a high bits.
                bits = inner + bits
            elif t in self.wires:
                name = t
                w = self.wires[name]
                if self.peek() == "[":
                    self.pop()
                    lo_tok = self.pop()
                    if self.peek() == ":":
                        self.pop()
                        hi_tok = self.pop()
                        if self.pop() != "]":
                            die("expected ]")
                        a = int(lo_tok)
                        b = int(hi_tok)
                        if a <= b:
                            rng = range(a, b + 1)
                        else:
                            rng = range(b, a + 1)
                        bits.extend(SigBit(name, k) for k in rng)
                    else:
                        if self.pop() != "]":
                            die("expected ]")
                        idx = int(lo_tok)
                        bits.append(SigBit(name, idx))
                else:
                    bits.extend(SigBit(name, k) for k in range(w.offset, w.offset + w.width))
            elif re.fullmatch(r"\d+'[01xXzZ?]+", t):
                width_s, val_s = t.split("'", 1)
                width = int(width_s)
                if not re.fullmatch(r"[01]+", val_s):
                    die(f"unsupported X/Z constant {t}")
                if len(val_s) != width:
                    # Yosys usually emits exact-width constants.
                    val_s = val_s.rjust(width, "0")[-width:]
                # Store little endian.
                bits.extend(SigBit(const=ch) for ch in reversed(val_s))
            elif re.fullmatch(r"'[01xXzZ?]+", t):
                val_s = t[1:]
                if not re.fullmatch(r"[01]+", val_s):
                    die(f"unsupported X/Z constant {t}")
                bits.extend(SigBit(const=ch) for ch in reversed(val_s))
            else:
                die(f"unsupported sigspec token {t!r}")
        return bits


def parse_sigspec(s: str, wires: Dict[str, Wire]) -> List[SigBit]:
    return SigParser(tokenize_sigspec(s, wires), wires).parse()


# -----------------------------
# RTLIL parser
# -----------------------------

def parse_rtlil(text: str) -> Dict[str, Module]:
    modules: Dict[str, Module] = {}
    cur: Optional[Module] = None
    cur_cell: Optional[Cell] = None

    # Strip comments beginning with #.
    lines = []
    for raw in text.splitlines():
        line = raw.split("#", 1)[0].rstrip()
        if line.strip():
            lines.append(line)

    for raw in lines:
        line = raw.strip()
        if line.startswith("attribute "):
            continue

        if line.startswith("module "):
            if cur is not None:
                die("nested module")
            name = line.split()[1]
            cur = Module(name=name, wires={}, cells=[], connects=[])
            continue

        if line == "end":
            if cur_cell is not None:
                assert cur is not None
                cur.cells.append(cur_cell)
                cur_cell = None
            elif cur is not None:
                modules[cur.name] = cur
                cur = None
            else:
                die("unexpected end")
            continue

        if cur is None:
            continue

        if cur_cell is not None:
            if line.startswith("parameter "):
                parts = line.split(maxsplit=2)
                if len(parts) != 3:
                    die(f"bad parameter line: {line}")
                cur_cell.params[parts[1]] = parse_param_value(parts[2])
            elif line.startswith("connect "):
                m = re.match(r"connect\s+(\S+)\s+(.+)$", line)
                if not m:
                    die(f"bad cell connect line: {line}")
                port = m.group(1)
                sig = parse_sigspec(m.group(2), cur.wires)
                cur_cell.conns[port] = sig
            else:
                die(f"unsupported cell line: {line}")
            continue

        if line.startswith("wire "):
            toks = line.split()
            width = 1
            offset = 0
            input_port = None
            output_port = None
            i = 1
            while i < len(toks) - 1:
                if toks[i] == "width":
                    width = int(toks[i + 1])
                    i += 2
                elif toks[i] == "offset":
                    offset = int(toks[i + 1])
                    i += 2
                elif toks[i] == "input":
                    input_port = int(toks[i + 1])
                    i += 2
                elif toks[i] == "output":
                    output_port = int(toks[i + 1])
                    i += 2
                else:
                    die(f"unsupported wire modifier in line: {line}")
            name = toks[-1]
            cur.wires[name] = Wire(name=name, width=width, offset=offset,
                                   input_port=input_port, output_port=output_port)
            continue

        if line.startswith("cell "):
            parts = line.split()
            if len(parts) != 3:
                die(f"bad cell line: {line}")
            cur_cell = Cell(kind=parts[1], name=parts[2], params={}, conns={})
            continue

        if line.startswith("connect "):
            rest = line[len("connect "):].strip()
            # Split lhs and rhs. LHS is one sigspec token/group. In canonical RTLIL it is
            # commonly a wire or bit-select. This parser handles lhs until first whitespace
            # unless it starts with { ... }.
            if rest.startswith("{"):
                depth = 0
                cut = None
                for idx, ch in enumerate(rest):
                    if ch == "{":
                        depth += 1
                    elif ch == "}":
                        depth -= 1
                        if depth == 0:
                            cut = idx + 1
                            break
                if cut is None:
                    die(f"bad connect lhs: {line}")
                lhs_s = rest[:cut]
                rhs_s = rest[cut:].strip()
            else:
                # include optional [n] or [a:b]
                m = re.match(r"(\\\S+(?:\s*\[\s*\d+(?:\s*:\s*\d+)?\s*\])?)\s+(.+)$", rest)
                if not m:
                    die(f"bad connect line: {line}")
                lhs_s, rhs_s = m.group(1), m.group(2)
            lhs = parse_sigspec(lhs_s, cur.wires)
            rhs = parse_sigspec(rhs_s, cur.wires)
            if len(lhs) != len(rhs):
                die(f"connect width mismatch in line: {line}")
            cur.connects.append((lhs, rhs))
            continue

        # Reject high-level process/memory constructs.
        if line.startswith(("process ", "switch ", "case ", "sync ", "memory ")):
            die(f"unsupported high-level RTLIL construct: {line}")

        die(f"unsupported RTLIL line: {line}")

    if cur is not None:
        die("unterminated module")
    return modules


# -----------------------------
# Bit-vector expression construction
# -----------------------------

@dataclasses.dataclass
class ExprRef:
    expr: str
    width: int
    deps: Set[str]


class Translator:
    def __init__(self, mod: Module):
        self.mod = mod
        self.bit_driver: Dict[SigBit, SigBit] = {}  # alias connects only, bit-level
        self.state_wires: Set[str] = set()
        self.next_exprs: Dict[str, ExprRef] = {}
        self.nodes: Dict[str, Node] = {}
        self.comb_wire_names: Set[str] = set()
        self.comb_outputs: Dict[str, ExprRef] = {}

    def width_of_bits(self, bits: List[SigBit]) -> int:
        return len(bits)

    def bits_name_if_whole_wire(self, bits: List[SigBit]) -> Optional[str]:
        if not bits:
            return None
        if any(b.is_const() for b in bits):
            return None
        wname = bits[0].wire
        if wname is None or any(b.wire != wname for b in bits):
            return None
        w = self.mod.wires[wname]
        expected = list(range(w.offset, w.offset + w.width))
        got = [b.index for b in bits]
        return wname if got == expected else None

    def resolve_bit(self, b: SigBit) -> SigBit:
        seen = set()
        while not b.is_const() and b in self.bit_driver:
            if b in seen:
                die(f"alias cycle involving {b}")
            seen.add(b)
            b = self.bit_driver[b]
        return b

    def sig_expr(self, bits: List[SigBit]) -> ExprRef:
        bits = [self.resolve_bit(b) for b in bits]
        const_val = bits_to_int(bits)
        if const_val is not None:
            return ExprRef(bv_const(const_val, len(bits)), len(bits), set())

        whole = self.bits_name_if_whole_wire(bits)
        if whole is not None:
            if whole in self.comb_wire_names:
                return ExprRef(smt_def_name(whole), self.mod.wires[whole].width, {whole})
            return ExprRef(smt_name(whole), self.mod.wires[whole].width, set())

        # If all bits are from same wire in a contiguous range, use extract.
        if all(not b.is_const() for b in bits):
            wname = bits[0].wire
            if wname and all(b.wire == wname for b in bits):
                idxs = [b.index for b in bits]
                if idxs == list(range(idxs[0], idxs[0] + len(idxs))):
                    base = ExprRef(smt_def_name(wname), self.mod.wires[wname].width, {wname}) \
                        if wname in self.comb_wire_names else ExprRef(smt_name(wname), self.mod.wires[wname].width, set())
                    if len(idxs) == base.width and idxs[0] == self.mod.wires[wname].offset:
                        return base
                    hi = idxs[-1] - self.mod.wires[wname].offset
                    lo = idxs[0] - self.mod.wires[wname].offset
                    return ExprRef(f"((_ extract {hi} {lo}) {base.expr})", len(bits), set(base.deps))

        # General concatenate of individual bits, MSB first.
        parts: List[str] = []
        deps: Set[str] = set()
        for b in reversed(bits):
            if b.is_const():
                parts.append("#b" + b.const)
            else:
                wname = b.wire
                base = ExprRef(smt_def_name(wname), self.mod.wires[wname].width, {wname}) \
                    if wname in self.comb_wire_names else ExprRef(smt_name(wname), self.mod.wires[wname].width, set())
                bitpos = b.index - self.mod.wires[wname].offset
                parts.append(f"((_ extract {bitpos} {bitpos}) {base.expr})")
                deps |= base.deps
        if len(parts) == 1:
            return ExprRef(parts[0], 1, deps)
        return ExprRef(f"(concat {' '.join(parts)})", len(parts), deps)

    def param_int(self, cell: Cell, name: str, default: Optional[int] = None) -> int:
        if name not in cell.params:
            if default is None:
                die(f"cell {cell.name} missing parameter {name}")
            return default
        return parse_int_token(cell.params[name])

    def conn(self, cell: Cell, port: str) -> ExprRef:
        if port not in cell.conns:
            die(f"cell {cell.name} missing connection {port}")
        return self.sig_expr(cell.conns[port])

    def conn_bits(self, cell: Cell, port: str) -> List[SigBit]:
        if port not in cell.conns:
            die(f"cell {cell.name} missing connection {port}")
        return cell.conns[port]

    def add_node(self, out_bits: List[SigBit], expr: ExprRef) -> None:
        name = self.bits_name_if_whole_wire(out_bits)
        if name is None:
            die("cell output must drive a whole declared wire in this conservative version")
        if name in self.nodes:
            die(f"multiple combinational drivers for wire {name}")
        self.nodes[name] = Node(name=name, width=expr.width, expr=expr.expr, deps=set(expr.deps))

    def translate_cell_expr(self, cell: Cell) -> Optional[Tuple[List[SigBit], ExprRef]]:
        k = cell.kind

        # Registers.
        if k in {"$dff", "$adff", "$sdff", "$dffe", "$sdffe"}:
            qbits = self.conn_bits(cell, "\\Q")
            qname = self.bits_name_if_whole_wire(qbits)
            if qname is None:
                die(f"register {cell.name} Q must be whole wire")
            if qname in self.state_wires:
                die(f"multiple register drivers for {qname}")
            self.state_wires.add(qname)

            d = self.conn(cell, "\\D")
            expr = d

            if k == "$dffe":
                en = self.conn(cell, "\\EN")
                pol = self.param_int(cell, "\\EN_POLARITY", 1)
                en_cond = f"(= {en.expr} #b{pol})"
                expr = ExprRef(f"(ite {en_cond} {d.expr} {smt_name(qname)})", d.width, d.deps)

            elif k == "$sdff":
                rst = self.conn(cell, "\\SRST")
                pol = self.param_int(cell, "\\SRST_POLARITY", 1)
                rst_val = self.param_int(cell, "\\SRST_VALUE")
                cond = f"(= {rst.expr} #b{pol})"
                expr = ExprRef(f"(ite {cond} {bv_const(rst_val, d.width)} {d.expr})",
                               d.width, d.deps | rst.deps)

            elif k == "$adff":
                rst = self.conn(cell, "\\ARST")
                pol = self.param_int(cell, "\\ARST_POLARITY", 1)
                rst_val = self.param_int(cell, "\\ARST_VALUE")
                cond = f"(= {rst.expr} #b{pol})"
                expr = ExprRef(f"(ite {cond} {bv_const(rst_val, d.width)} {d.expr})",
                               d.width, d.deps | rst.deps)

            elif k == "$sdffe":
                en = self.conn(cell, "\\EN")
                rst = self.conn(cell, "\\SRST")
                en_pol = self.param_int(cell, "\\EN_POLARITY", 1)
                rst_pol = self.param_int(cell, "\\SRST_POLARITY", 1)
                rst_val = self.param_int(cell, "\\SRST_VALUE")
                rst_cond = f"(= {rst.expr} #b{rst_pol})"
                en_cond = f"(= {en.expr} #b{en_pol})"
                hold = smt_name(qname)
                expr_s = f"(ite {rst_cond} {bv_const(rst_val, d.width)} (ite {en_cond} {d.expr} {hold}))"
                expr = ExprRef(expr_s, d.width, d.deps | rst.deps | en.deps)

            if qname in self.next_exprs:
                die(f"multiple next-state definitions for {qname}")
            self.next_exprs[qname] = expr
            return None

        # Combinational cells.
        def binop(op: str) -> Tuple[List[SigBit], ExprRef]:
            a = self.conn(cell, "\\A")
            b = self.conn(cell, "\\B")
            y = self.conn_bits(cell, "\\Y")
            width = len(y)
            if a.width != b.width:
                die(f"{cell.name}: width mismatch")
            return y, ExprRef(f"({op} {a.expr} {b.expr})", width, a.deps | b.deps)

        def cmpop(op: str, signed: bool = False) -> Tuple[List[SigBit], ExprRef]:
            a = self.conn(cell, "\\A")
            b = self.conn(cell, "\\B")
            y = self.conn_bits(cell, "\\Y")
            if len(y) != 1:
                die(f"{cell.name}: comparison output must be 1 bit")
            if a.width != b.width:
                die(f"{cell.name}: comparison width mismatch")
            e = f"(ite ({op} {a.expr} {b.expr}) #b1 #b0)"
            return y, ExprRef(e, 1, a.deps | b.deps)

        if k == "$not":
            a = self.conn(cell, "\\A")
            y = self.conn_bits(cell, "\\Y")
            return y, ExprRef(f"(bvnot {a.expr})", len(y), a.deps)
        if k == "$logic_not":
            a = self.conn(cell, "\\A")
            y = self.conn_bits(cell, "\\Y")
            if len(y) != 1:
                die(f"{cell.name}: logical-not output must be 1 bit")
            expr = f"(ite (= {a.expr} {bv_const(0, a.width)}) #b1 #b0)"
            return y, ExprRef(expr, 1, a.deps)
        if k == "$and":
            return binop("bvand")
        if k == "$or":
            return binop("bvor")
        if k == "$xor":
            return binop("bvxor")
        if k == "$xnor":
            y, e = binop("bvxor")
            return y, ExprRef(f"(bvnot {e.expr})", e.width, e.deps)
        if k == "$add":
            return binop("bvadd")
        if k == "$sub":
            return binop("bvsub")
        if k == "$mul":
            return binop("bvmul")
        if k == "$eq":
            return cmpop("=")
        if k == "$ne":
            a = self.conn(cell, "\\A")
            b = self.conn(cell, "\\B")
            y = self.conn_bits(cell, "\\Y")
            return y, ExprRef(f"(ite (not (= {a.expr} {b.expr})) #b1 #b0)", 1, a.deps | b.deps)
        if k == "$lt":
            signed = self.param_int(cell, "\\A_SIGNED", 0) or self.param_int(cell, "\\B_SIGNED", 0)
            return cmpop("bvslt" if signed else "bvult")
        if k == "$le":
            signed = self.param_int(cell, "\\A_SIGNED", 0) or self.param_int(cell, "\\B_SIGNED", 0)
            return cmpop("bvsle" if signed else "bvule")
        if k == "$gt":
            signed = self.param_int(cell, "\\A_SIGNED", 0) or self.param_int(cell, "\\B_SIGNED", 0)
            return cmpop("bvsgt" if signed else "bvugt")
        if k == "$ge":
            signed = self.param_int(cell, "\\A_SIGNED", 0) or self.param_int(cell, "\\B_SIGNED", 0)
            return cmpop("bvsge" if signed else "bvuge")
        if k == "$mux":
            a = self.conn(cell, "\\A")
            b = self.conn(cell, "\\B")
            s = self.conn(cell, "\\S")
            y = self.conn_bits(cell, "\\Y")
            if s.width != 1:
                die(f"{cell.name}: only 1-bit mux select supported")
            if a.width != b.width or a.width != len(y):
                die(f"{cell.name}: mux width mismatch")
            return y, ExprRef(f"(ite (= {s.expr} #b1) {b.expr} {a.expr})",
                              len(y), a.deps | b.deps | s.deps)
        if k == "$pmux":
            a = self.conn(cell, "\\A")
            b = self.conn(cell, "\\B")
            s = self.conn(cell, "\\S")
            y = self.conn_bits(cell, "\\Y")
            width = self.param_int(cell, "\\WIDTH")
            s_width = self.param_int(cell, "\\S_WIDTH")
            if a.width != width or len(y) != width:
                die(f"{cell.name}: pmux data width mismatch")
            if b.width != width * s_width or s.width != s_width:
                die(f"{cell.name}: pmux input width mismatch")

            # B is S_WIDTH adjacent WIDTH-bit choices. If multiple select bits
            # are asserted, the higher-indexed choice has priority, matching
            # Yosys's RTLIL simulation semantics.
            expr = a.expr
            for i in range(s_width):
                lo = i * width
                hi = lo + width - 1
                choice = f"((_ extract {hi} {lo}) {b.expr})"
                selected = f"((_ extract {i} {i}) {s.expr})"
                expr = f"(ite (= {selected} #b1) {choice} {expr})"
            return y, ExprRef(expr, width, a.deps | b.deps | s.deps)
        if k == "$reduce_or":
            a = self.conn(cell, "\\A")
            y = self.conn_bits(cell, "\\Y")
            if len(y) != 1:
                die(f"{cell.name}: reduce output must be 1 bit")
            return y, ExprRef(f"(ite (= {a.expr} {bv_const(0, a.width)}) #b0 #b1)", 1, a.deps)
        if k == "$reduce_bool":
            a = self.conn(cell, "\\A")
            y = self.conn_bits(cell, "\\Y")
            if len(y) != 1:
                die(f"{cell.name}: reduce output must be 1 bit")
            return y, ExprRef(f"(ite (= {a.expr} {bv_const(0, a.width)}) #b0 #b1)", 1, a.deps)
        if k == "$reduce_and":
            a = self.conn(cell, "\\A")
            y = self.conn_bits(cell, "\\Y")
            if len(y) != 1:
                die(f"{cell.name}: reduce output must be 1 bit")
            return y, ExprRef(f"(ite (= {a.expr} {bv_const((1 << a.width) - 1, a.width)}) #b1 #b0)", 1, a.deps)
        if k == "$shl" or k == "$sshl":
            a = self.conn(cell, "\\A")
            b = self.conn(cell, "\\B")
            y = self.conn_bits(cell, "\\Y")
            # SMT shift amount must have same width as first arg.
            amt = b.expr if b.width == a.width else (
                f"((_ zero_extend {a.width - b.width}) {b.expr})" if b.width < a.width
                else f"((_ extract {a.width-1} 0) {b.expr})"
            )
            return y, ExprRef(f"(bvshl {a.expr} {amt})", len(y), a.deps | b.deps)
        if k == "$shr" or k == "$sshr":
            a = self.conn(cell, "\\A")
            b = self.conn(cell, "\\B")
            y = self.conn_bits(cell, "\\Y")
            signed = (k == "$sshr") or self.param_int(cell, "\\A_SIGNED", 0)
            amt = b.expr if b.width == a.width else (
                f"((_ zero_extend {a.width - b.width}) {b.expr})" if b.width < a.width
                else f"((_ extract {a.width-1} 0) {b.expr})"
            )
            op = "bvashr" if signed else "bvlshr"
            return y, ExprRef(f"({op} {a.expr} {amt})", len(y), a.deps | b.deps)

        die(f"unsupported cell kind {k} in cell {cell.name}")

    def collect_alias_connects(self) -> None:
        """
        Treat direct connect lhs=rhs as bit-level aliasing. Only allowed before
        cells are translated. Multiple drivers are rejected.
        """
        for lhs, rhs in self.mod.connects:
            if len(lhs) != len(rhs):
                die("connect width mismatch")
            for l, r in zip(lhs, rhs):
                if l.is_const():
                    die("cannot drive constant")
                if l in self.bit_driver:
                    die(f"multiple connect drivers for {l}")
                self.bit_driver[l] = r

    def translate(self) -> None:
        # Reject memory declarations/cells early.
        for c in self.mod.cells:
            if c.kind.startswith("$mem"):
                die("memories are not supported yet")

        # Record all combinational cell outputs before translating expressions,
        # so references to cells appearing later in the RTLIL are still emitted
        # as combinational helper references.
        register_kinds = {"$dff", "$adff", "$sdff", "$dffe", "$sdffe"}
        for c in self.mod.cells:
            if c.kind not in register_kinds and "\\Y" in c.conns:
                name = self.bits_name_if_whole_wire(c.conns["\\Y"])
                if name is None:
                    die(f"cell {c.name} Y must drive a whole wire")
                self.comb_wire_names.add(name)

        self.collect_alias_connects()

        # First pass: translate cells in file order. Dependencies may refer to nodes
        # not yet defined; topological sort below catches this.
        for c in self.mod.cells:
            r = self.translate_cell_expr(c)
            if r is not None:
                y, e = r
                self.add_node(y, e)

        # Outputs that are not state wires are combinational output views.
        for w in self.mod.wires.values():
            if w.output_port is not None:
                self.comb_outputs[w.name] = self.sig_expr(
                    [SigBit(w.name, i) for i in range(w.offset, w.offset + w.width)]
                )

        self.check_comb_acyclic()

    def check_comb_acyclic(self) -> List[str]:
        # Dependencies only among comb nodes.
        deps = {n: set(d for d in node.deps if d in self.nodes) for n, node in self.nodes.items()}
        rev = defaultdict(set)
        indeg = {n: len(ds) for n, ds in deps.items()}
        for n, ds in deps.items():
            for d in ds:
                rev[d].add(n)
        q = deque(sorted(n for n, deg in indeg.items() if deg == 0))
        order = []
        while q:
            n = q.popleft()
            order.append(n)
            for m in sorted(rev[n]):
                indeg[m] -= 1
                if indeg[m] == 0:
                    q.append(m)
        if len(order) != len(self.nodes):
            cycle = [n for n, deg in indeg.items() if deg > 0]
            die(f"combinational dependency cycle among: {cycle}")
        self.topo_order = order
        return order

    def emit_vmt(self) -> str:
        state_names = sorted(self.state_wires)
        input_names = sorted(w.name for w in self.mod.wires.values()
                             if w.input_port is not None and w.name not in state_names)
        output_names = sorted(w.name for w in self.mod.wires.values() if w.output_port is not None)

        out: List[str] = []
        out.append("; generated by rtlil_to_vmt.py")
        out.append("(set-logic QF_BV)")
        out.append("")

        out.append("; inputs")
        for n in input_names:
            w = self.mod.wires[n]
            out.append(f"(declare-fun {smt_name(n)} () {bv_sort(w.width)})")
        out.append("")

        out.append("; state variables")
        for n in state_names:
            w = self.mod.wires[n]
            out.append(f"(declare-fun {smt_name(n)} () {bv_sort(w.width)})")
            out.append(f"(declare-fun {smt_next_name(n)} () {bv_sort(w.width)})")
            out.append(f"(define-fun {smt_name(n + '$next_rel')} () Bool "
                       f"(! (= {smt_next_name(n)} {smt_next_name(n)}) :next {smt_next_name(n)}))")
        out.append("")

        out.append("; combinational definitions, dependency sorted")
        for n in self.topo_order:
            node = self.nodes[n]
            out.append(f"(define-fun {smt_def_name(n)} () {bv_sort(node.width)}")
            out.append(f"  {node.expr})")
        out.append("")

        out.append("; output definitions")
        for n in output_names:
            w = self.mod.wires[n]
            e = self.comb_outputs[n]
            out.append(f"(define-fun {smt_name(n + '$out')} () {bv_sort(w.width)}")
            out.append(f"  {e.expr})")
        out.append("")

        out.append("; next-state expression definitions")
        for n in state_names:
            w = self.mod.wires[n]
            if n not in self.next_exprs:
                # Undriven state holds value.
                e = ExprRef(smt_name(n), w.width, set())
            else:
                e = self.next_exprs[n]
            if e.width != w.width:
                die(f"next-state width mismatch for {n}: {e.width} vs {w.width}")
            out.append(f"(define-fun {smt_name(n + '$next_expr')} () {bv_sort(w.width)}")
            out.append(f"  {e.expr})")
        out.append("")

        # Minimal init: unconstrained unless reset semantics were encoded by an explicit initial block.
        # VMT wants an init predicate. We emit true and let the equivalence harness add reset assumptions.
        out.append("(define-fun init () Bool true)")
        out.append("")

        conjuncts = []
        for n in state_names:
            conjuncts.append(f"(= {smt_next_name(n)} {smt_name(n + '$next_expr')})")
        if not conjuncts:
            trans_body = "true"
        elif len(conjuncts) == 1:
            trans_body = conjuncts[0]
        else:
            trans_body = "(and\n    " + "\n    ".join(conjuncts) + ")"
        out.append("(define-fun trans () Bool")
        out.append(f"  {trans_body})")
        out.append("")

        # Common VMT-style annotations. Different consumers vary slightly;
        # these keep init/trans recognizable to simple readers.
        out.append("(assert (! init :init true))")
        out.append("(assert (! trans :trans true))")
        out.append("")
        return "\n".join(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("rtlil", help="input RTLIL file")
    ap.add_argument("-o", "--output", help="output VMT/SMT2 file")
    ap.add_argument("-m", "--module", help="module name; default is first module")
    args = ap.parse_args()

    text = Path(args.rtlil).read_text()
    mods = parse_rtlil(text)
    if not mods:
        die("no modules found")

    if args.module:
        if args.module not in mods and ("\\" + args.module) in mods:
            mod = mods["\\" + args.module]
        elif args.module in mods:
            mod = mods[args.module]
        else:
            die(f"module {args.module!r} not found; available: {', '.join(mods)}")
    else:
        mod = next(iter(mods.values()))

    tr = Translator(mod)
    tr.translate()
    out = tr.emit_vmt()

    if args.output:
        Path(args.output).write_text(out)
    else:
        print(out)


if __name__ == "__main__":
    main()
