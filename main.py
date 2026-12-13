"""
J.A.R.V.I.S. — Main Application Entry Point
==========================================
Run this file directly from Visual Studio Code or your terminal:
    python3 main.py

Options:
    python3 main.py              -> Interactive menu (or press Enter to launch Streamlit UI)
    python3 main.py --ui         -> Directly launches the Streamlit Web Dashboard
    python3 main.py --digest     -> Sends the Daily Digest email immediately
    python3 main.py --revision   -> Sends an Urgent Course Announcement email
    python3 main.py --test       -> Runs the full 185 test suite
"""

import os
import sys
import subprocess
from pathlib import Path

# Ensure project root is in python path
ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.chdir(ROOT)


def launch_ui():
    """Launch the interactive Streamlit Web Dashboard."""
    print("\n🚀 Launching JARVIS Streamlit Web Dashboard on http://localhost:8501 ...")
    print("👉 Open your browser to: http://localhost:8501\n")
    try:
        subprocess.run([sys.executable, "-m", "streamlit", "run", "ui/app.py"], cwd=ROOT)
    except KeyboardInterrupt:
        print("\n👋 JARVIS UI stopped.")


def send_digest(revision=False):
    """Trigger the daily digest or urgent announcement script."""
    mode = "URGENT ANNOUNCEMENT" if revision else "DAILY DIGEST"
    print(f"\n📧 Checking {mode} via Gmail SMTP (force disabled, standard duplicate lock active) ...")
    cmd = [sys.executable, "scripts/run_daily_digest.py", "--once"]
    if revision:
        cmd.append("--revision")
    subprocess.run(cmd, cwd=ROOT)


def run_tests():
    """Run the unit and integration tests."""
    print("\n🧪 Running JARVIS Automated Test Suite ...\n")
    res = subprocess.run([sys.executable, "-m", "pytest", "tests/"], cwd=ROOT)
    if res.returncode != 0:
        subprocess.run([sys.executable, "-m", "unittest", "discover", "-s", "tests"], cwd=ROOT)


def start_daemon():
    """Start the 24/7 background scheduler daemon."""
    print("\n⏰ Starting JARVIS Daily Digest Scheduler Daemon (checks every 30s) ...")
    try:
        subprocess.run([sys.executable, "scripts/run_daily_digest.py", "--daemon"], cwd=ROOT)
    except KeyboardInterrupt:
        print("\n👋 Scheduler daemon stopped.")


def main():
    # Handle direct command-line flags
    if len(sys.argv) > 1:
        flag = sys.argv[1].lower().strip("-")
        if flag in ["ui", "streamlit", "web", "app"]:
            launch_ui()
            return
        elif flag in ["digest", "daily", "email"]:
            send_digest(revision=False)
            return
        elif flag in ["revision", "urgent", "announcement"]:
            send_digest(revision=True)
            return
        elif flag in ["test", "tests", "pytest"]:
            run_tests()
            return
        elif flag in ["daemon", "scheduler", "worker"]:
            start_daemon()
            return

    # Interactive Terminal Menu (when opening and running in VS Code)
    print("\n" + "=" * 62)
    print("  🤖 J.A.R.V.I.S. — Academic AI Assistant (Project Runner)")
    print("=" * 62)
    print("  [1] Launch Interactive Streamlit Web UI (Default)")
    print("  [2] Send Daily Digest Email to Inbox Now")
    print("  [3] Send Urgent Course Announcement Email Now")
    print("  [4] Run Full Automated Test Suite (185 Tests)")
    print("  [5] Start Background Scheduler Daemon (7:30 AM Trigger)")
    print("  [0] Exit")
    print("=" * 62)

    try:
        choice = input("👉 Select an option [1-5] (or press Enter for [1]): ").strip()
    except (EOFError, KeyboardInterrupt):
        choice = "1"

    if choice == "2":
        send_digest(revision=False)
    elif choice == "3":
        send_digest(revision=True)
    elif choice == "4":
        run_tests()
    elif choice == "5":
        start_daemon()
    elif choice == "0":
        print("Goodbye!")
    else:
        launch_ui()


if __name__ == "__main__":
    main()
