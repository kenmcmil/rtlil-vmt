"""
test_rtlil_to_vmt.py

Pytest regression test for rtlil_to_vmt.py using the counter_controller example.

Expected layout:
  rtlil_to_vmt.py
  test_rtlil_to_vmt.py

Run:
  pytest -q

Requires:
  yosys in PATH
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path


COUNTER_CONTROLLER_SV = r"""
module counter_controller (
    input  logic       clk,
    input  logic       rst,
    input  logic       start,
    input  logic       stop,

    output logic [3:0] count,
    output logic       running
);

    logic [1:0] state;

    localparam IDLE    = 2'b00;
    localparam RUNNING = 2'b01;
    localparam DONE    = 2'b10;

    always_ff @(posedge clk) begin
        if (rst) begin
            state <= IDLE;
            count <= 4'd0;
        end else begin
            case (state)

                IDLE: begin
                    count <= 4'd0;
                    if (start)
                        state <= RUNNING;
                end

                RUNNING: begin
                    count <= count + 4'd1;

                    if (stop)
                        state <= DONE;
                end

                DONE: begin
                    state <= IDLE;
                end

                default: begin
                    state <= IDLE;
                end

            endcase
        end
    end

    assign running = (state == RUNNING);

endmodule
"""


def run(cmd: list[str], *, cwd: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        cmd,
        cwd=cwd,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=True,
    )


def test_counter_controller_yosys_rtlil_to_vmt(tmp_path: Path) -> None:
    if shutil.which("yosys") is None:
        import pytest
        pytest.skip("yosys not found in PATH")

    repo = Path(__file__).resolve().parent
    translator = repo / "rtlil_to_vmt.py"
    assert translator.exists(), f"missing translator: {translator}"

    sv = tmp_path / "counter_controller.sv"
    il = tmp_path / "counter_controller.il"
    vmt = tmp_path / "counter_controller.vmt"
    ys = tmp_path / "counter_controller.ys"

    sv.write_text(COUNTER_CONTROLLER_SV)

    ys.write_text(
        f"""
read_verilog -sv {sv}
hierarchy -check -top counter_controller
proc
opt_clean
opt_expr
opt_clean
check
write_rtlil {il}
""".strip()
    )

    run(["yosys", "-q", "-s", str(ys)], cwd=tmp_path)
    assert il.exists()
    rtlil_text = il.read_text()

    # Regression guard for Yosys-generated names that may contain ':'.
    # The translator should treat RTLIL names as opaque tokens.
    assert "cell " in rtlil_text

    run([sys.executable, str(translator), str(il), "-o", str(vmt)], cwd=tmp_path)
    assert vmt.exists()
    out = vmt.read_text()

    # Basic VMT/SMT-LIB shape.
    assert "(set-logic QF_BV)" in out
    assert "(define-fun init () Bool true)" in out
    assert "(define-fun trans () Bool" in out
    assert "(assert (! init :init true))" in out
    assert "(assert (! trans :trans true))" in out

    # State variables and next-state variables should be declared.
    assert "|count|" in out
    assert "|count$next|" in out
    assert "|state|" in out
    assert "|state$next|" in out

    # Inputs should be declared.
    assert "|rst|" in out
    assert "|start|" in out
    assert "|stop|" in out

    # Outputs should have output definitions.
    assert "|running$out|" in out
    assert "|count$out|" in out

    # Combinational definitions should be emitted as define-fun helpers,
    # not only macro-expanded into trans.
    assert "$comb|" in out

    # There should be concrete next-state expression definitions.
    assert "|count$next_expr|" in out
    assert "|state$next_expr|" in out


def test_yosys_dollar_identifier_punctuation_parses(tmp_path: Path) -> None:
    """
    Reduced parser regression: Yosys-generated $ identifiers may contain
    punctuation that is otherwise meaningful in a sigspec. The parser must
    treat a declared wire name as opaque.
    """
    repo = Path(__file__).resolve().parent
    translator = repo / "rtlil_to_vmt.py"
    assert translator.exists(), f"missing translator: {translator}"

    il = tmp_path / "colon_cell.il"
    vmt = tmp_path / "colon_cell.vmt"

    il.write_text(
        r"""
module \top
  wire input 1 \a
  wire input 2 \b
  wire output 3 \y
  wire $procmux$12_CMP:42\generated
  cell $and $procmux$12_CMP0:42
    parameter \A_SIGNED 0
    parameter \A_WIDTH 1
    parameter \B_SIGNED 0
    parameter \B_WIDTH 1
    parameter \Y_WIDTH 1
    connect \A \a
    connect \B \b
    connect \Y $procmux$12_CMP:42\generated
  end
  connect \y $procmux$12_CMP:42\generated
end
""".strip()
    )

    run([sys.executable, str(translator), str(il), "-o", str(vmt)], cwd=tmp_path)
    out = vmt.read_text()
    assert "|$procmux$12_CMP:42_backslash_generated$comb|" in out
    assert "\\generated" not in out
    assert "|y$out|" in out
    assert "bvand" in out
