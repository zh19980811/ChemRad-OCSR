"""Single-request Qwen3-VL cache bridge, batch size 1, frozen inference only.

This is NOT an aLoRA-trained adapter. The pilot loads existing ordinary-LoRA
weights into PEFT's actual ALoraLinearVariant to test altered activation.
Only an immutable, text-only BASE prefix may be reused across modes.
Adapted suffix KV is never passed back to the base path.
"""
import contextlib
import copy
import hashlib
import time

import torch


def cache_digest(cache):
    digest = hashlib.sha256()
    for layer in cache.layers:
        for name in ('keys', 'values'):
            value = getattr(layer, name)
            digest.update(value.detach().contiguous().cpu().numpy().tobytes())
    return digest.hexdigest()


class CacheBridge:
    def __init__(self, model, processor, invocation):
        self.model = model
        self.processor = processor
        self.invocation = invocation
        self.qwen = model.get_base_model()
        self.device = next(model.parameters()).device
        self.eos = self.qwen.generation_config.eos_token_id
        self.eos = set(self.eos if isinstance(self.eos, list) else [self.eos])

    def encode(self, history, generation=True):
        return self.processor.apply_chat_template(
            history, tokenize=True, add_generation_prompt=generation,
            return_dict=True, return_tensors='pt').to(self.device)

    def select(self, mode):
        assert mode in ('base', 'ordinary', 'alora')
        self.model.set_adapter('alora_probe' if mode == 'alora' else 'default')
        self.model.eval()
        self.model.requires_grad_(False)
        return self.model.disable_adapter() if mode == 'base' else contextlib.nullcontext()

    def position(self, x):
        return self.qwen.model.get_rope_index(
            x['input_ids'], image_grid_thw=x.get('image_grid_thw'),
            video_grid_thw=x.get('video_grid_thw'), attention_mask=x['attention_mask'])

    def invocation_start(self, ids):
        ids = ids[0].tolist()
        matches = [i for i in range(len(ids) - len(self.invocation) + 1)
                   if ids[i:i + len(self.invocation)] == self.invocation]
        assert matches, 'Native invocation header not found'
        return matches[-1]

    @torch.inference_mode()
    def prefix(self, history):
        assert all(part['type'] != 'image' for msg in history for part in msg['content']), \
            'Pilot permits ONLY text-only clean prefixes; multimodal prefix caching is not implemented'
        x = self.encode(history, generation=False)
        pos, _ = self.position(x)
        torch.cuda.synchronize()
        start = time.perf_counter()
        with self.select('base'):
            output = self.model(**x, position_ids=pos, use_cache=True, logits_to_keep=1)
        torch.cuda.synchronize()
        return dict(ids=x['input_ids'].clone(), kv=output.past_key_values,
                    build_seconds=time.perf_counter() - start,
                    sha256=cache_digest(output.past_key_values), provenance='base_only_text_prefix')

    @torch.inference_mode()
    def generate(self, history, mode, cap, prefix=None):
        prepared = time.perf_counter()
        x = self.encode(history)
        pos, delta = self.position(x)
        total = x['input_ids'].shape[1]
        offset = total - self.invocation_start(x['input_ids']) if mode == 'alora' else None
        reused = 0
        kv = None
        copy_seconds = 0.0
        if prefix is not None:
            assert mode in ('base', 'alora'), 'Ordinary-LoRA cannot consume base prefix KV'
            assert prefix['provenance'] == 'base_only_text_prefix'
            reused = prefix['ids'].shape[1]
            assert reused < total
            assert torch.equal(x['input_ids'][:, :reused], prefix['ids']), 'Prefix token mismatch'
            assert torch.equal(pos[:, :, :reused], torch.arange(reused, device=self.device).view(1, 1, -1).expand(3, 1, -1))
            if mode == 'alora':
                assert reused <= total - offset, 'Cannot reuse base KV after activation'
            torch.cuda.synchronize()
            started = time.perf_counter()
            kv = copy.deepcopy(prefix['kv'])
            torch.cuda.synchronize()
            copy_seconds = time.perf_counter() - started
        preparation_seconds = time.perf_counter() - prepared
        kwargs = {k: v for k, v in x.items() if k not in ('input_ids', 'attention_mask', 'position_ids', 'token_type_ids')}
        # Direct forward deliberately retains NEW images when cache_position > 0.
        # Qwen's stock prepare_inputs_for_generation drops them at that point.
        torch.cuda.synchronize()
        started = time.perf_counter()
        with self.select(mode):
            extra = {'alora_offsets': [offset]} if mode == 'alora' else {}
            output = self.model(
                input_ids=x['input_ids'][:, reused:], attention_mask=x['attention_mask'],
                position_ids=pos[:, :, reused:], cache_position=torch.arange(reused, total, device=self.device),
                past_key_values=kv, use_cache=True, logits_to_keep=1, **kwargs, **extra)
            torch.cuda.synchronize()
            prefill_seconds = time.perf_counter() - started
            logits = output.logits[:, -1, :].detach().float().cpu()
            tokens = []
            for step in range(cap):
                token = output.logits[:, -1, :].argmax(dim=-1, keepdim=True)
                token_id = int(token.item())
                tokens.append(token_id)
                if token_id in self.eos or step == cap - 1:
                    break
                absolute_position = total + step
                decode_pos = (torch.tensor([absolute_position], device=self.device).view(1, 1, 1)
                              + delta.view(1, 1, 1)).expand(3, 1, 1)
                output = self.model(
                    input_ids=token, attention_mask=torch.ones((1, absolute_position + 1), device=self.device, dtype=torch.long),
                    position_ids=decode_pos, cache_position=torch.tensor([absolute_position], device=self.device),
                    past_key_values=output.past_key_values, use_cache=True, logits_to_keep=1,
                    **({'alora_offsets': [1]} if mode == 'alora' else {}))
        torch.cuda.synchronize()
        generation_seconds = time.perf_counter() - started
        if prefix is not None:
            assert cache_digest(prefix['kv']) == prefix['sha256'], 'Clean prefix mutated!'
        record = dict(mode=mode, text=self.processor.decode(tokens, skip_special_tokens=True,
                          clean_up_tokenization_spaces=False), tokens=tokens,
                      input_tokens=total, reused_base_prefix_tokens=reused,
                      forwarded_prefill_tokens=total - reused, activation_start=total - offset if offset else None,
                      preparation_seconds=preparation_seconds, cache_copy_seconds=copy_seconds,
                      prefill_seconds=prefill_seconds, generation_seconds=generation_seconds,
                      end_to_end_seconds=preparation_seconds + generation_seconds,
                      reached_cap=len(tokens) == cap and tokens[-1] not in self.eos,
                      clean_prefix_unchanged=prefix is not None)
        return record, logits
