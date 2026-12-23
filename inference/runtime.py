import torch
from pathlib import Path
from peft import LoraConfig,PeftModel
from peft.tuners.lora.variants import ALoraLinearVariant
from transformers import AutoProcessor,Qwen3VLForConditionalGeneration
from .cache_bridge import CacheBridge
import hashlib


def verify_adapter(ADAPTER):
    with (Path(ADAPTER) / 'adapter_model.safetensors').open('rb') as stream:
        digest = hashlib.sha256()
        for block in iter(lambda: stream.read(1048576), b''):
            digest.update(block)
    if digest.hexdigest() != '9d418dc7ee7deac5a8a03fff8628c36df26083e04238f60e00433a93a2047dc5':
        raise ValueError('Expected the ChemRad-OCSR paper adapter.')


def load(BASE, ADAPTER):
    verify_adapter(ADAPTER)
    p=AutoProcessor.from_pretrained(BASE,min_pixels=784,max_pixels=262144,local_files_only=True)
    b=Qwen3VLForConditionalGeneration.from_pretrained(BASE,torch_dtype=torch.float16,
        device_map={'':'cuda:0'},attn_implementation='sdpa',local_files_only=True).eval()
    m=PeftModel.from_pretrained(b,ADAPTER,is_trainable=False,local_files_only=True).eval()
    invocation=p.tokenizer.encode('<|im_start|>user\n',add_special_tokens=False)
    c=LoraConfig.from_pretrained(ADAPTER,local_files_only=True)
    c.alora_invocation_tokens=invocation;c.inference_mode=True
    m.add_adapter('alora_probe',c)
    m.base_model._cast_adapter_dtype(adapter_name='alora_probe',autocast_adapter_dtype=True)
    loaded=m.load_adapter(ADAPTER,adapter_name='alora_probe',is_trainable=False,local_files_only=True)
    assert not loaded.missing_keys and not loaded.unexpected_keys
    count=0
    for module in m.modules():
        if hasattr(module,'lora_A') and 'alora_probe' in module.lora_A:
            module.lora_variant['alora_probe']=ALoraLinearVariant()
            assert torch.equal(module.lora_A['default'].weight,module.lora_A['alora_probe'].weight)
            assert torch.equal(module.lora_B['default'].weight,module.lora_B['alora_probe'].weight)
            count+=1
    assert count==144
    m.requires_grad_(False)
    return CacheBridge(m,p,invocation)

