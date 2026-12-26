"""Tests for the FLUX instrumented VM and its metrics report."""
import importlib.util
import os

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _load(module_name, filename):
    """Load a sibling module by path so the test works under any import mode."""
    path = os.path.join(REPO_ROOT, filename)
    spec = importlib.util.spec_from_file_location(module_name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


metrics = _load("flux_metrics", "metrics.py")

HALT = 0x00
MOVI = 0x18
INC = 0x08
DEC = 0x09
PUSH = 0x0C
POP = 0x0D
ADD = 0x20
SUB = 0x21
MUL = 0x22
DIV = 0x23
MOD = 0x24
CMP_EQ = 0x2C
CMP_LT = 0x2D
CMP_GT = 0x2E
JZ = 0x3C
JNZ = 0x3D


def _run(bytecode, initial=None):
    vm = metrics.InstrumentedVM()
    return vm.run(bytecode, initial)


class TestExecution:
    def test_movi_sets_a_register(self):
        regs, m = _run([MOVI, 0, 42, HALT])
        assert regs[0] == 42
        assert m.total_instructions == 2

    def test_movi_sign_extends_its_immediate(self):
        regs, _ = _run([MOVI, 0, 0xFF, HALT])
        assert regs[0] == -1

    def test_inc_and_dec_change_the_register(self):
        regs, _ = _run([MOVI, 0, 5, INC, 0, DEC, 0, HALT])
        assert regs[0] == 5

    def test_arithmetic_operands(self):
        regs, _ = _run([MOVI, 0, 10, MOVI, 1, 3, ADD, 2, 0, 1, HALT])
        assert regs[2] == 13

    def test_subtraction(self):
        regs, _ = _run([MOVI, 0, 10, MOVI, 1, 3, SUB, 2, 0, 1, HALT])
        assert regs[2] == 7

    def test_multiplication(self):
        regs, _ = _run([MOVI, 0, 6, MOVI, 1, 7, MUL, 2, 0, 1, HALT])
        assert regs[2] == 42

    def test_integer_division(self):
        regs, _ = _run([MOVI, 0, 10, MOVI, 1, 3, DIV, 2, 0, 1, HALT])
        assert regs[2] == 3

    def test_division_by_zero_leaves_the_target_untouched(self):
        regs, _ = _run([MOVI, 0, 10, MOVI, 1, 0, DIV, 2, 0, 1, HALT])
        assert regs[2] == 0

    def test_modulo(self):
        regs, _ = _run([MOVI, 0, 10, MOVI, 1, 3, MOD, 2, 0, 1, HALT])
        assert regs[2] == 1

    def test_comparisons(self):
        regs, _ = _run([
            MOVI, 0, 5, MOVI, 1, 5, CMP_EQ, 2, 0, 1,
            MOVI, 3, 5, MOVI, 4, 9, CMP_LT, 5, 3, 4,
            MOVI, 6, 9, MOVI, 7, 5, CMP_GT, 8, 6, 7,
            HALT,
        ])
        assert regs[2] == 1
        assert regs[5] == 1
        assert regs[8] == 1

    def test_unknown_opcode_is_skipped(self):
        _, m = _run([0x7E, HALT])
        assert m.total_instructions == 2

    def test_initial_registers_are_honoured(self):
        regs, _ = _run([HALT], initial={3: 99})
        assert regs[3] == 99

    def test_the_vm_stops_at_the_instruction_limit(self):
        # JZ with a zero offset jumps to itself, so the VM must hit the limit.
        _, m = _run([JZ, 0, 0x00, 0x00])
        assert m.total_instructions == 100000


class TestMetricCollection:
    def test_cycles_are_counted_per_instruction(self):
        _, m = _run([MOVI, 0, 42, HALT])
        assert m.total_cycles == 3

    def test_register_writes_are_tracked(self):
        _, m = _run([MOVI, 0, 10, INC, 0, HALT])
        assert m.register_writes[0] == 2
        assert 0 not in m.register_reads

    def test_register_reads_are_tracked(self):
        _, m = _run([MOVI, 0, 10, MOVI, 1, 3, ADD, 2, 0, 1, HALT])
        assert m.register_reads[0] == 1
        assert m.register_reads[1] == 1

    def test_stack_depth_is_tracked(self):
        _, m = _run([PUSH, 0, PUSH, 0, POP, 0, POP, 0, HALT])
        assert m.max_stack_depth == 2

    def test_taken_branch_is_counted(self):
        _, m = _run([MOVI, 0, 0, JZ, 0, 1, 0, HALT])
        assert m.branch_taken == 1
        assert m.branch_not_taken == 0

    def test_untaken_branch_is_counted(self):
        _, m = _run([MOVI, 0, 1, JZ, 0, 1, 0, HALT])
        assert m.branch_not_taken == 1
        assert m.branch_taken == 0

    def test_jnz_is_counted(self):
        _, m = _run([MOVI, 0, 1, JNZ, 0, 1, 0, HALT])
        assert m.branch_taken == 1

    def test_per_opcode_statistics(self):
        _, m = _run([MOVI, 0, 10, MOVI, 1, 20, ADD, 2, 0, 1, HALT])
        assert "MOVI" in m.per_opcode
        assert "ADD" in m.per_opcode
        assert m.per_opcode["MOVI"].count == 2
        assert m.per_opcode["MOVI"].total_cycles == 4
        assert m.per_opcode["MOVI"].avg_cycles == 2.0
        assert m.per_opcode["ADD"].max_cycles == 2

    def test_throughput_is_reported(self):
        _, m = _run([MOVI, 0, 42, HALT])
        assert m.instructions_per_second > 0

    def test_reset_clears_the_counters(self):
        vm = metrics.InstrumentedVM()
        vm.run([MOVI, 0, 42, HALT])
        _, m = vm.run([HALT])
        assert m.total_instructions == 1


class TestMarkdownReport:
    def test_report_contains_the_summary(self):
        _, m = _run([MOVI, 0, 42, HALT])
        report = m.to_markdown()
        assert "# FLUX Execution Metrics" in report
        assert "## Summary" in report
        assert "IPS" in report

    def test_report_lists_hot_opcodes(self):
        _, m = _run([MOVI, 0, 10, MOVI, 1, 20, ADD, 2, 0, 1, HALT])
        report = m.to_markdown()
        assert "## Hot Opcodes" in report
        assert "MOVI" in report

    def test_report_lists_register_activity(self):
        _, m = _run([MOVI, 0, 10, MOVI, 1, 20, ADD, 2, 0, 1, HALT])
        report = m.to_markdown()
        assert "## Register Activity" in report
        assert "R0" in report


class TestFactorialProgram:
    def test_factorial_program_computes_720(self):
        bc = [MOVI, 0, 6, MOVI, 1, 1, MUL, 1, 1, 0, DEC, 0, JNZ, 0, 0xFA, 0, HALT]
        regs, m = _run(bc)
        assert regs[1] == 720
        assert m.branch_taken > 0
