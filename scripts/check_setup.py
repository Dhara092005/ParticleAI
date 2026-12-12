"""Diagnose setup before starting Streamlit; never install, download or train automatically."""

import argparse

from src.setup_checks import data_check, environment_check, model_check


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--environment-only", action="store_true")
    args = parser.parse_args()
    environment = environment_check()
    checks = [environment]
    if not args.environment_only:
        checks.append(data_check())
        if environment.ready:
            checks.append(model_check()[0])
    for check in checks:
        print(f"[{'OK' if check.ready else 'ACTION NEEDED'}] {check.title}\n{check.detail}\n")
    if not environment.ready:
        print("Use Python 3.12: python -m pip install -r requirements-lock.txt")
    elif not args.environment_only:
        print("Next steps and initial-training commands: README.md#guided-first-run-setup")
    return 0 if all(check.ready for check in checks) else 1


if __name__ == "__main__":
    raise SystemExit(main())
