"""First-run model download for a new install (DRAFT for the public release; not run on the development PC).
Shows each model's size and a progress bar, skips what is already there, and never needs an account or key.

Usage:  .venv\\Scripts\\python.exe install_models.py [--best]     (--best also gets the Qwen3-TTS voice, 4.3 GB)
"""
import argparse
import shutil
import sys
from pathlib import Path

MODELS = [
    # (name shown to the user, Hugging Face repo, approx GB, needed for)
    ("Live English voice (Chatterbox turbo, MIT)", "ResembleAI/chatterbox-turbo", 3.8, "all"),
    ("Best-quality voice (Qwen3-TTS 1.7B VoiceDesign, Apache-2.0)", "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign", 4.3, "best"),
]


def free_gb(path):
    return shutil.disk_usage(path).free / 1e9


def get_hf(repo, label, gb):
    from huggingface_hub import snapshot_download
    print(f"\n{label}: about {gb:.1f} GB")
    snapshot_download(repo)          # shows its own progress bars; resumes if interrupted
    print("  done")


def get_demucs():
    print("\nVoice remover (Demucs htdemucs, MIT): about 0.3 GB")
    from demucs.pretrained import get_model
    get_model("htdemucs")
    print("  done")


def get_panns():
    print("\nLaugh and gasp finder (PANNs CNN14, CC BY 4.0): about 0.3 GB")
    try:
        from panns_inference import AudioTagging
        AudioTagging(checkpoint_path=None, device="cpu")
        print("  done")
    except Exception as e:
        print(f"  skipped ({e}); reactions will not be kept until this is installed")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--best", action="store_true", help="also download the best-quality voice (6 GB video memory; on 4-5 GB cards only for the optional low-memory mode)")
    a = ap.parse_args()
    need = sum(gb for _, _, gb, use in MODELS if use == "all" or a.best) + 0.6
    home = Path.home()
    print(f"About {need:.1f} GB will be downloaded. Free space: {free_gb(home):.1f} GB.")
    if free_gb(home) < need + 2:
        print("Not enough free disk space. Free some space and run this again.")
        sys.exit(1)
    for label, repo, gb, use in MODELS:
        if use == "all" or a.best:
            get_hf(repo, label, gb)
    get_demucs()
    get_panns()
    print("\nAll models are ready. Start the engine with start-engine.")


if __name__ == "__main__":
    main()
