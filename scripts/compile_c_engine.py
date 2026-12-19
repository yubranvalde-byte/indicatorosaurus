#!/usr/bin/env python3
"""
compile_c_engine.py
===================
Deterministic script to compile the C quantitative engine into a shared library (libsortbuslines.so)
and verify FFI ctypes 80-byte Stock struct alignment.
"""

import os
import sys
import math
import subprocess
import ctypes

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
C_SOURCE = os.path.join(PROJECT_ROOT, "c_kernel", "financial_engine.c")
SO_OUTPUT = os.path.join(PROJECT_ROOT, "c_kernel", "libsortbuslines.so")


def _verify_abi_layout(fm_mod):
    expected_size = 80
    actual_size = ctypes.sizeof(fm_mod.Stock)
    dtype = fm_mod.STOCK_STRUCT_DTYPE
    assert actual_size == expected_size, (
        f"Struct alignment mismatch! Expected {expected_size} bytes, got {actual_size} bytes."
    )
    assert dtype.itemsize == expected_size, (
        f"NumPy dtype mismatch! Expected {expected_size} bytes, got {dtype.itemsize} bytes."
    )
    assert dtype.isalignedstruct, "STOCK_STRUCT_DTYPE must have align=True (isalignedstruct=True)."
    assert dtype.fields["ticker"][1] == fm_mod.Stock.ticker.offset == 0, "ticker offset mismatch"
    assert dtype.fields["indicators"][1] == fm_mod.Stock.indicators.offset == 8, "indicators offset mismatch"
    assert dtype.fields["final_score"][1] == fm_mod.Stock.final_score.offset == 72, "final_score offset mismatch"
    print(f"[compile_c_engine] ABI OK: Stock & STOCK_STRUCT_DTYPE aligned at {actual_size} bytes (offsets 0, 8, 72).")


def _verify_runtime_parity(fm_mod):
    assert fm_mod.lib is not None, "Expected compiled C shared library to load on Linux host."
    cols = fm_mod.INDICATOR_COLUMNS
    rows = [
        {"Ticker": "TIED_B", **{c: 50.0 for c in cols}},
        {"Ticker": "TIED_A", **{c: 50.0 for c in cols}},
        {"Ticker": "~00002", **{c: 95.0 if i == 0 else 50.0 for i, c in enumerate(cols)}},
        {"Ticker": "ABCDEFG1", **{c: 60.0 if i == 0 else 50.0 for i, c in enumerate(cols)}},
        {"Ticker": "ABCDEFG2", **{c: 60.0 if i == 0 else 50.0 for i, c in enumerate(cols)}},
        {"Ticker": "LOW", **{c: 10.0 for c in cols}},
        {"Ticker": "HIGH", **{c: 90.0 for c in cols}},
    ]
    weight_cases = [
        [25, 20, 25, 0, 5, 0, 0, 0, 15, 10, 0, 0, 0, 0, 0, 0],
        [5.0, -10.0] + [0.0] * 14,
        [0.1, 0.2, -0.3] + [0.0] * 13,
        [1e308, 1e308, 1.0] + [0.0] * 13,
    ]
    real_lib = fm_mod.lib
    for idx, w in enumerate(weight_cases):
        c_res = fm_mod.run_financial_engine(rows, w)
        try:
            fm_mod.lib = None
            py_res = fm_mod.run_financial_engine(rows, w)
        finally:
            fm_mod.lib = real_lib
        assert [r["Ticker"] for r in c_res] == [r["Ticker"] for r in py_res], (
            f"Ranking order mismatch on case {idx}: C={c_res} vs Py={py_res}"
        )
        for rc, rp in zip(c_res, py_res):
            assert math.isclose(rc["FinalScore"], rp["FinalScore"], abs_tol=1e-9, rel_tol=1e-9), (
                f"Score mismatch on case {idx} ({rc['Ticker']}): C={rc['FinalScore']} vs Py={rp['FinalScore']}"
            )
    print("[compile_c_engine] PARITY OK: C kernel and NumPy fallback match across all weight/tie/collision cases.")


def compile_c_engine():
    print(f"[compile_c_engine] Target C file: {C_SOURCE}")
    print(f"[compile_c_engine] Output shared library: {SO_OUTPUT}")

    if not os.path.exists(C_SOURCE):
        print(f"Error: C source file '{C_SOURCE}' not found.", file=sys.stderr)
        sys.exit(1)

    tmp_so = SO_OUTPUT + ".tmp"
    tmp_so_rel = "c_kernel/libsortbuslines.so.tmp"
    compilers_to_try = [
        (["gcc", "-O3", "-std=c11", "-shared", "-fPIC", "-Wall", "-Wextra", C_SOURCE, "-o", tmp_so, "-lm"], tmp_so),
    ]
    if os.name == "nt":
        compilers_to_try.append(
            (["wsl", "gcc", "-O3", "-std=c11", "-shared", "-fPIC", "-Wall", "-Wextra", "c_kernel/financial_engine.c", "-o", tmp_so_rel, "-lm"], tmp_so)
        )

    compiled = False
    for cmd, out_tmp in compilers_to_try:
        print(f"[compile_c_engine] Trying compiler command: {' '.join(cmd)}")
        try:
            res = subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, cwd=PROJECT_ROOT)
            if res.stdout:
                print(res.stdout)
            if res.stderr:
                print(res.stderr)
            if os.path.exists(out_tmp) and os.path.getsize(out_tmp) > 0:
                os.replace(out_tmp, SO_OUTPUT)
                compiled = True
                break
        except (subprocess.CalledProcessError, FileNotFoundError) as e:
            print(f"[compile_c_engine] Command '{cmd[0]}' failed or not found: {e}")
        finally:
            if os.path.exists(out_tmp):
                try:
                    os.remove(out_tmp)
                except OSError:
                    pass

    if not compiled:
        if os.name == "nt":
            print(
                "[compile_c_engine] INFO: No working GCC/WSL compiler available on this Windows host. "
                "Existing Linux ELF 'c_kernel/libsortbuslines.so' was left untouched (it is built for "
                "Linux/Render deployment via build.sh and cannot load natively on Windows)."
            )
        else:
            print("Error: 'gcc' could not compile the C shared library.", file=sys.stderr)
            sys.exit(1)

    # Verify FFI Stock struct alignment (and runtime parity on Linux)
    sys.path.insert(0, os.path.join(PROJECT_ROOT, "core_logic"))
    try:
        import financial_module as fm_mod
        _verify_abi_layout(fm_mod)
        if os.name != "nt":
            _verify_runtime_parity(fm_mod)
            print("[compile_c_engine] SUCCESS: Linux ELF loaded and runtime C-vs-NumPy parity verified.")
        else:
            print(
                "[compile_c_engine] Windows host note: 'c_kernel/libsortbuslines.so' is a Linux ELF binary "
                "targeting Linux/Render (build.sh) and cannot load natively on Windows "
                f"(financial_module.lib is {fm_mod.lib}; runtime uses parity-matched NumPy fallback)."
            )
    except Exception as err:
        print(f"Verification error: {err}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    compile_c_engine()
