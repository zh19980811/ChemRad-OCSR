import os
from pathlib import Path
from threading import Lock

from routing.image_gate import classify
from routing.policy import decide, dispatch, recognition_intent

# PEFT changes the selected adapter on the shared model.
model_lock = Lock()
TRANSCRIBE = "Please generate the SMILES representation of this molecule."


def load_engine():
    from .runtime import load
    return load(os.environ["CHEMRAD_BASE"], os.environ["CHEMRAD_ADAPTER"])


def message(role, text, image=None):
    parts = [{"type": "image", "image": Path(image).resolve().as_uri()}] if image else []
    return {"role": role, "content": parts + [{"type": "text", "text": text}]}


class Conversation:
    def __init__(self, engine):
        self.engine = engine
        self.history = []
        self.prefix = None

    def ask(self, prompt, image=None, mode="Auto"):
        if mode not in {"Auto", "Dialogue", "Recognition"}:
            raise ValueError("Unknown mode")
        if mode == "Recognition" and not image:
            raise ValueError("Attach one structure image.")
        prompt = prompt.strip() or (TRANSCRIBE if image else "")
        if not prompt:
            raise ValueError("Enter a question or attach a structure image.")
        if mode == "Auto":
            checks = [classify(image)] if image and recognition_intent(prompt) else []
            route = decide(prompt, checks)
        else:
            enabled = mode == "Recognition"
            route = dict(action="specialist" if enabled else "base", adapter_enabled=enabled)
        history = self.history + [message("user", prompt, image)]
        def generate(_, enabled):
            from .beam_decode import decode
            with model_lock:
                if enabled and self.prefix is None and self.history and all(
                    part["type"] == "text" for turn in self.history for part in turn["content"]
                ):
                    self.prefix = self.engine.prefix(self.history)
                if enabled:
                    return decode(self.engine, history, 384, 4, prefix=self.prefix)
                result, _ = self.engine.generate(history, "base", 256, prefix=self.prefix)
                return result
        result = dispatch({"prompt": prompt}, route, generate)
        self.history = history + [message("assistant", result["text"])]
        return {"text": result["text"], "route": route["action"],
                "reused_tokens": result.get("reused_base_prefix_tokens", 0)}
