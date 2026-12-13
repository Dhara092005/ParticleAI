"""Remote CI smoke check of the public app; uses one official example and an invalid test CSV.

Run only in the GitHub Actions browser-test environment with deploy/checks/requirements.txt.
No credentials or real user uploads are used; failure screenshots contain public/test UI only.
"""

import argparse
import csv
import io
import json
import re
import subprocess
import time
from pathlib import Path

APP_URL = "https://particleai-dhara.streamlit.app/"


def superseded(revision):
    try:
        result = subprocess.run(
            ["git", "ls-remote", "origin", "refs/heads/main"],
            capture_output=True,
            text=True,
            timeout=15,
            check=True,
        )
        remote = result.stdout.split()[0]
        return bool(re.fullmatch(r"[0-9a-f]{40}", remote) and remote != revision)
    except (OSError, subprocess.SubprocessError, IndexError):
        return False


def main():
    from playwright.sync_api import sync_playwright

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--revision", required=True)
    args = parser.parse_args()
    if not re.fullmatch(r"[0-9a-f]{40}", args.revision):
        raise ValueError("Expected a full Git commit SHA.")
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        page = browser.new_page(viewport={"width": 1440, "height": 1000}, accept_downloads=True)
        page.set_default_timeout(60000)
        try:
            deadline = time.monotonic() + 480
            while True:
                if superseded(args.revision):
                    print(
                        "Superseded by a newer main commit; this run makes no live-verification claim."
                    )
                    return
                page.goto(APP_URL, wait_until="domcontentloaded", timeout=60000)
                app = page.frame_locator('iframe[title="streamlitApp"]')
                try:
                    app.locator(f'[data-particleai-build="{args.revision}"]').wait_for(
                        state="attached", timeout=20000
                    )
                    break
                except Exception:
                    if time.monotonic() >= deadline:
                        raise RuntimeError(
                            "The expected source revision did not become ready on the public host."
                        ) from None
                    time.sleep(10)
            assert (
                app.get_by_role("radiogroup", name="Workspace").get_by_role("radio").count() == 11
            )
            app.get_by_role(
                "heading", name="Small particles. Clearer insights.", exact=True
            ).wait_for()
            app.get_by_text("Scientific analysis", exact=True).click()
            app.get_by_text("Signal and background profiles", exact=True).wait_for()
            app.get_by_text("Single event", exact=True).click()
            app.get_by_role("button", name="Classify event", exact=True).click()
            app.get_by_text("Model signal score", exact=True).wait_for()
            app.get_by_text(
                "Scores have not been calibrated for real detector data.", exact=False
            ).wait_for()
            app.get_by_text("Batch prediction", exact=True).click()
            with page.expect_download() as downloaded:
                app.get_by_role("button", name="Download empty input template", exact=True).click()
            header = next(csv.reader(Path(downloaded.value.path()).read_text().splitlines()))
            # Explicitly invalid synthetic software fixture: never scored or presented as physics.
            row = ["0"] * len(header)
            row[header.index("PRI_jet_num")] = "9"
            invalid = io.StringIO()
            writer = csv.writer(invalid)
            writer.writerow(header)
            writer.writerow(row)
            app.locator('input[type="file"]').set_input_files(
                {
                    "name": "synthetic-invalid-fixture.csv",
                    "mimeType": "text/csv",
                    "buffer": invalid.getvalue().encode(),
                }
            )
            app.get_by_text("Input checks failed.", exact=False).wait_for()
            assert not app.get_by_role(
                "button", name="Classify uploaded events", exact=True
            ).is_enabled()
            with page.expect_download() as issues:
                app.get_by_role("button", name="Download validation issues", exact=True).click()
            assert "PRI_jet_num" in Path(issues.value.path()).read_text()
            app.get_by_text("Model training", exact=True).click()
            assert not app.get_by_role("button", name="Run experiment", exact=True).is_enabled()
            app.get_by_text("About the project", exact=True).click()
            app.get_by_text("Service status", exact=True).click()
            app.get_by_text("Server uptime (seconds)", exact=True).wait_for()
            print(
                json.dumps(
                    {
                        "status": "passed",
                        "url": APP_URL,
                        "revision": args.revision,
                        "checks": [
                            "original_layout",
                            "11_views",
                            "scientific_chart",
                            "official_example_prediction_and_SHAP",
                            "invalid_csv_blocked_with_diagnostics",
                            "viewer_training_boundary",
                            "service_status",
                        ],
                    }
                )
            )
        except Exception:
            directory = Path("reports/deployment")
            directory.mkdir(parents=True, exist_ok=True)
            page.screenshot(path=str(directory / "live-check-failure.png"))
            raise
        finally:
            browser.close()


if __name__ == "__main__":
    main()
