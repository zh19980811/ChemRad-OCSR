"""DECIMER SavedModel CPU inference, isolated from the GPU PyTorch process.

Preprocessing follows the authors' public classifier. The model's scalar
output is a logit; sigmoid <= 0.000089 means chemical, not the opposite.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import time
import traceback

os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')
os.environ.setdefault('OMP_NUM_THREADS', '4')


def sha(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            result.update(block)
    return result.hexdigest()


def main(args):
    import numpy as np
    import tensorflow as tf
    import PIL
    from PIL import Image
    tf.config.set_visible_devices([], 'GPU')
    tf.config.threading.set_intra_op_parallelism_threads(4)
    tf.config.threading.set_inter_op_parallelism_threads(2)
    inputs = json.loads(Path(args.inputs).read_text(encoding='utf-8'))
    assert len({r['image_sha256'] for r in inputs}) == len(inputs), 'Duplicate image hashes'
    model_root = Path(args.model)
    model_hashes = {p.relative_to(model_root).as_posix(): sha(p)
                    for p in sorted(model_root.rglob('*')) if p.is_file()}
    assert 'saved_model.pb' in model_hashes and any(s.startswith('variables/') for s in model_hashes)
    model = tf.saved_model.load(str(model_root))
    fn = model.signatures['serving_default']
    _, keyword = fn.structured_input_signature
    assert len(keyword) == 1, keyword
    input_name = next(iter(keyword))
    outputs = []
    for row in inputs:
        result = dict(row, error=None)
        start = time.perf_counter()
        try:
            assert sha(row['image_path']) == row['image_sha256']
            with Image.open(row['image_path']) as original:
                img = original.copy()
            if img.mode == 'RGBA':
                background = Image.new('RGB', img.size, 'white')
                background.paste(img, mask=img.getchannel('A'))
                img = background
            img = img.convert('L').convert('RGB')
            old = img.size
            ratio = 224 / max(old)
            size = (max(1, int(old[0] * ratio)), max(1, int(old[1] * ratio)))
            if old != (224, 224):
                img = img.resize(size, Image.Resampling.LANCZOS)
            else:
                size = old
            canvas = Image.new('RGB', (224, 224), 'white')
            canvas.paste(img, ((224 - size[0]) // 2, (224 - size[1]) // 2))
            array = tf.keras.applications.efficientnet.preprocess_input(np.asarray(canvas, dtype=np.float32))
            values = fn(**{input_name: tf.convert_to_tensor(array[None, ...])})
            assert len(values) == 1
            logits = np.asarray(next(iter(values.values()))).reshape(-1)
            assert len(logits) == 1 and math.isfinite(float(logits[0]))
            score = float(tf.math.sigmoid(float(logits[0])).numpy())
            result.update(score=score, is_chemical_structure=score <= args.threshold)
        except Exception:
            result.update(error=traceback.format_exc(), score=None, is_chemical_structure=False)
        result['classifier_cpu_seconds'] = time.perf_counter() - start
        outputs.append(result)
    data = dict(classifier='DECIMER Image Classifier', threshold=args.threshold,
                score_direction='Lower means chemical; sigmoid of SavedModel logit',
                model_files_sha256=model_hashes, script_sha256=sha(__file__),
                tensorflow=tf.__version__, pillow=PIL.__version__, cpu_only=True, images=outputs)
    with Path(args.output).open('x', encoding='utf-8') as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2)
    print(json.dumps({'n': len(outputs), 'errors': sum(bool(r['error']) for r in outputs),
                      'chemical': sum(r['is_chemical_structure'] for r in outputs), 'output': args.output}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', required=True)
    parser.add_argument('--inputs', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--threshold', type=float, default=0.000089)
    main(parser.parse_args())
