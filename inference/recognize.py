import argparse
import os

from .session import TRANSCRIBE, load_engine, message


def main():
    parser = argparse.ArgumentParser(description="Transcribe one structure with the original ChemRad LoRA.")
    parser.add_argument("image")
    parser.add_argument(
        "--fit640", action="store_true",
        help="Use the follow-up protocol: resize the longer side to 640 px before Qwen processing.",
    )
    args = parser.parse_args()
    if args.fit640:
        from .fit640 import transcribe
        print(transcribe(args.image, TRANSCRIBE, os.environ["CHEMRAD_BASE"], os.environ["CHEMRAD_ADAPTER"]))
        return
    result, _ = load_engine().generate([message("user", TRANSCRIBE, args.image)], "ordinary", 384)
    print(result["text"])


if __name__ == "__main__":
    main()
