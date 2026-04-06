"""
Run All Energy Macro-Causal Verification Projects
===================================================
Usage:
    python run_all.py          # run all 6 projects
    python run_all.py 1 3 5    # run specific projects
"""
import sys, os, time
sys.path.insert(0, os.path.dirname(__file__))

PROJECTS = {
    1: ("01_carry_factor",        "Commodity Carry Factor"),
    2: ("02_granger_causality",   "Granger Causality Tests"),
    3: ("03_event_study",         "Event Study: Sanctions & Export Controls"),
    4: ("04_var_impulse_response","VAR / Impulse Response Analysis"),
    5: ("05_regime_switching",    "Markov Regime-Switching"),
    6: ("06_china_policy_impact", "China Policy Impact"),
}


def run_project(num: int):
    module_name, title = PROJECTS[num]
    print(f"\n{'#' * 70}")
    print(f"  PROJECT {num}: {title}")
    print(f"{'#' * 70}\n")
    t0 = time.time()
    try:
        mod = __import__(module_name)
        mod.run()
        elapsed = time.time() - t0
        print(f"\n  [OK] Project {num} completed in {elapsed:.1f}s")
    except Exception as e:
        elapsed = time.time() - t0
        print(f"\n  [FAIL] Project {num} FAILED after {elapsed:.1f}s: {e}")
        import traceback
        traceback.print_exc()


def main():
    # Parse which projects to run
    if len(sys.argv) > 1:
        nums = [int(x) for x in sys.argv[1:] if x.isdigit()]
    else:
        nums = list(PROJECTS.keys())

    print("=" * 70)
    print("ENERGY MACRO-CAUSAL VERIFICATION SUITE")
    print(f"Running projects: {nums}")
    print("=" * 70)

    t_total = time.time()

    # Pre-fetch data once
    print("\n[PRE-FETCH] Loading shared data ...")
    from data_loader import load_all
    load_all(force=False)

    for num in nums:
        if num in PROJECTS:
            run_project(num)
        else:
            print(f"  Unknown project: {num}")

    elapsed = time.time() - t_total
    print(f"\n{'=' * 70}")
    print(f"ALL DONE — {len(nums)} projects in {elapsed:.0f}s")
    print(f"Reports saved to: {os.path.join('data', 'reports')}")
    print(f"{'=' * 70}")


if __name__ == "__main__":
    main()
