import argparse
from .session import TRANSCRIBE, load_engine, message


def main():
    parser = argparse.ArgumentParser(description="Transcribe one structure with the original ChemRad LoRA.")
    parser.add_argument("image")
    args = parser.parse_args()
    result, _ = load_engine().generate([message("user", TRANSCRIBE, args.image)], "ordinary", 384)
    print(result["text"])


if __name__ == "__main__":
    main()
