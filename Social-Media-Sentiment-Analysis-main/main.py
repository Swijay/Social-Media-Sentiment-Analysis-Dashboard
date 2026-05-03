"""
main.py  –  Project entry point
---------------------------------
Runs the full pipeline in sequence:
  1. Generate dataset (if not present)
  2. Train model
  3. Launch Flask dashboard

Usage:
  python main.py              # run all steps
  python main.py --skip-train # skip training (model already exists)
  python main.py --data-only  # only generate dataset
"""

import os
import sys
import argparse
import subprocess

ROOT = os.path.dirname(os.path.abspath(__file__))


def generate_data():
    print("\n" + "─"*55)
    print("  STEP 1 │ Generating Synthetic Dataset …")
    print("─"*55)
    script = os.path.join(ROOT, "data", "generate_dataset.py")
    result = subprocess.run([sys.executable, script], cwd=ROOT)
    if result.returncode != 0:
        print("❌  Dataset generation failed. Aborting.")
        sys.exit(1)


def train_model():
    print("\n" + "─"*55)
    print("  STEP 2 │ Training Sentiment ML Model …")
    print("─"*55)
    script = os.path.join(ROOT, "src", "train_model.py")
    result = subprocess.run([sys.executable, script], cwd=ROOT)
    if result.returncode != 0:
        print("❌  Training failed. Aborting.")
        sys.exit(1)


def launch_dashboard():
    print("\n" + "─"*55)
    print("  STEP 3 │ Launching Flask Dashboard …")
    print("  URL    │ http://127.0.0.1:5001")
    print("─"*55)
    app_script = os.path.join(ROOT, "app", "app.py")
    subprocess.run([sys.executable, app_script], cwd=ROOT)


def main():
    parser = argparse.ArgumentParser(description="Social Media Sentiment Analysis Dashboard")
    parser.add_argument("--skip-train", action="store_true",
                        help="Skip training if model already exists")
    parser.add_argument("--data-only",  action="store_true",
                        help="Only generate the dataset and exit")
    args = parser.parse_args()

    data_path  = os.path.join(ROOT, "data",   "social_media_posts.csv")
    model_path = os.path.join(ROOT, "models", "sentiment_pipeline.pkl")

    # ── generate data ──────────────────────────────────────────────────────
    if not os.path.exists(data_path):
        generate_data()
    else:
        print(f"\n✅  Dataset found: {data_path}")

    if args.data_only:
        print("\nDone (data-only mode). Exiting.")
        return

    # ── train model ────────────────────────────────────────────────────────
    if not os.path.exists(model_path) or not args.skip_train:
        train_model()
    else:
        print(f"\n✅  Model found: {model_path}  (skipping training)")

    # ── launch dashboard ───────────────────────────────────────────────────
    launch_dashboard()


if __name__ == "__main__":
    main()
