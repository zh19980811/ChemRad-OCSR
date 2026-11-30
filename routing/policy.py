"""Inference-only current-input router; no labels or benchmark IDs are used."""
import re

VERSION = 'explicit-intent-decimer-enforced-guard-v2'


def recognition_intent(text):
    text = ' '.join(text.strip().lower().split())
    # Discussing/copying a notation is not asking to transcribe an image.
    if re.search(r'\b(copy|repeat|recall|summari[sz]e|translate|explain)\b|复制|重复|总结|翻译|解释', text):
        return False
    if re.search(r"(?:do not|don't|never)\s+(?:generate|output|transcribe).*smiles|不要.*(?:smiles|识别|转换)", text):
        return False
    if re.search(r'what (?:does .*smiles.*mean|is (?:the )?(?:meaning|definition) of smiles)|smiles.*(?:是什么意思|含义|定义)|\b(?:validate|validity)\b|smiles.*(?:有效吗|是否合法)', text):
        return False
    command = (
        re.search(r'\b(generate|produce|return|output|transcribe|extract|convert|recognize|recognise|read|write|give|provide)\b.*\bsmiles\b', text)
        or re.search(r'\b(recognize|recognise|transcribe)\b.*\b(chemical|molecular|structure)\b', text)
        or re.search(r'(生成|输出|提取|转换|转成|写成|给出).*smiles|识别.*(?:分子|化学|结构)', text)
    )
    # Interrogatives and short requests must refer to an imaged structure,
    # rather than merely mentioning the name of the notation.
    referent = re.search(r'\b(image|picture|drawing|shown|attached|depicted|molecule|structure)\b|图中|图里|这张|结构图|该分子', text)
    query = re.search(r'\b(?:what|which)\b.*\bsmiles\b|\bsmiles\b.*\b(?:of|for)\b|smiles.*(?:是什么|怎么写|如何表示)|(?:对应|用).*smiles', text)
    return bool(command or (referent and query))


def decide(text, image_decisions):
    intent = recognition_intent(text)
    if not intent:
        return dict(adapter_enabled=False, action='base', reason='not_explicit_structure_transcription', needs_clarification=False)
    if len(image_decisions) != 1:
        reason = 'no_current_image' if not image_decisions else 'unsupported_multiple_images'
    elif image_decisions[0].get('error'):
        reason = 'classifier_error_fallback'
    elif not image_decisions[0].get('is_chemical_structure', False):
        reason = 'image_not_classified_as_structure'
    else:
        return dict(adapter_enabled=True, action='specialist', reason='explicit_transcription_and_structure_image', needs_clarification=False)
    return dict(adapter_enabled=False, action='clarify', reason=reason, needs_clarification=True)


def dispatch(request, decision, generate):
    """The guard is enforced here, BEFORE any base/specialist generation."""
    if decision['action'] != 'clarify':
        result = generate(request, decision['adapter_enabled'])
        return dict(result, response_source='model', guarded=False)
    chinese = bool(re.search(r'[\u4e00-\u9fff]', request['prompt']))
    if decision['reason'] == 'no_current_image':
        text = '请上传一张清晰的化学结构图，再进行结构转写。' if chinese else 'Please upload one clear chemical structure diagram for transcription.'
    elif decision['reason'] == 'unsupported_multiple_images':
        text = '请一次提供一张清晰的化学结构图。' if chinese else 'Please provide one clear chemical structure diagram at a time.'
    elif decision['reason'] == 'classifier_error_fallback':
        text = '图片检查未完成，暂不进行结构转写。请重试。' if chinese else 'The image check failed. Please retry before structure transcription.'
    else:
        text = '未能将该图片识别为化学结构图，因此不进行结构转写。请提供清晰的化学结构图。' if chinese else 'This image was not identified as a chemical structure diagram. Structure transcription was not performed. Please provide a clear chemical structure diagram.'
    return dict(text=text, error=None, tokens=0, reached_token_cap=False, seconds=0,
                response_source='deterministic_input_guard', guarded=True)
