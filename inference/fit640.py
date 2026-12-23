"""Single-image inference with the preprocessing used in the 640 px follow-up."""

from PIL import Image, ImageOps


def resize_image(path):
    with Image.open(path) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
    w, h = image.size
    size = tuple(max(8, round(640 * side / max(w, h))) for side in (w, h))
    return image.resize(size, Image.Resampling.LANCZOS)


def transcribe(path, prompt, base, adapter):
    import torch
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoProcessor

    from .runtime import verify_adapter

    image = resize_image(path)
    verify_adapter(adapter)
    # The follow-up used the processor's own bounds after the external resize.
    processor = AutoProcessor.from_pretrained(base, local_files_only=True)
    processor.tokenizer.padding_side = "left"
    backbone = AutoModelForImageTextToText.from_pretrained(
        base, torch_dtype=torch.float16, device_map={"": 0}, local_files_only=True
    )
    model = PeftModel.from_pretrained(
        backbone, adapter, is_trainable=False, local_files_only=True
    ).eval()
    messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
    template = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[template], images=[image], padding=True, return_tensors="pt")
    inputs.pop("token_type_ids", None)
    inputs = {key: value.to("cuda:0") for key, value in inputs.items()}
    with torch.inference_mode():
        output = model.generate(
            **inputs, max_new_tokens=384, do_sample=False, num_beams=1, num_return_sequences=1
        )
    tokens = output[:, inputs["input_ids"].shape[1]:].cpu()
    text = processor.batch_decode(tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]
    return next((line.strip() for line in text.splitlines() if line.strip()), "")
