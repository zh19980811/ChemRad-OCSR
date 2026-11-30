# ChemRad-OCSR

ChemRad-OCSR reads chemical structure diagrams and generates SMILES using a radiochemistry-adapted Qwen3-VL-4B-Instruct model. The multi-turn demo lets a user ask a question, transcribe an uploaded diagram and discuss the predicted structure in the same conversation.

| Resource | Contents |
| --- | --- |
| [ChemRad-OCSR adapter](https://huggingface.co/DUTAOZHANG/ChemRad-OCSR) | Specialist LoRA weights |
| [Training data](https://huggingface.co/datasets/DUTAOZHANG/ChemRad-OCSR-Training) | Replay, 1M domain and 3M symbol-aware training pools |
| [Evaluation benchmark](https://huggingface.co/datasets/DUTAOZHANG/ChemRad-Benchmark) | Evaluation manifests |
| [Evaluation repository](https://github.com/zh19980811/chemrad-evaluation) | Metric definitions and scoring tools |

## Try the recorded conversation

From the repository root, run the following commands. The recorded four-turn example runs on CPU without model weights. It shows the input image, predicted SMILES, selected route and number of reused prefix tokens. The final two prompts are abbreviated for display.

```sh
python -m pip install streamlit==1.45.1 Pillow rdkit
python -m streamlit run demo/app.py
```

## Run live inference

The study used a CUDA environment with PyTorch 2.10.0+cu128, Transformers 4.57.0.dev0, PEFT 0.18.1 and Accelerate. The inference code uses the Qwen3-VL implementation and the aLoRA API in that environment. Install the demo dependencies above to use the web interface.

| Environment variable | Value |
| --- | --- |
| `CHEMRAD_BASE` | Local directory for [Qwen3-VL-4B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct) at revision `ebb281ec70b05090aa6165b016eac8ec08e71b17` |
| `CHEMRAD_ADAPTER` | Local directory containing the ChemRad-OCSR adapter weights and configuration |
| `CHEMRAD_CLASSIFIER` | DECIMER Image Classifier SavedModel directory for automatic image routing |
| `CHEMRAD_CLASSIFIER_PYTHON` | Python executable for the classifier, with TensorFlow 2.15.1 (CPU), NumPy and Pillow |

To transcribe one structure using ordinary LoRA and greedy decoding, run:

```sh
python -m inference.recognize demo/example.png
```

For multi-turn inference, launch the Streamlit app and select **Live conversation**. Ask a text question, then attach a diagram and request its SMILES. A follow-up text question can refer to the predicted string in the conversation history. **Auto** uses the request and image classifier to select the route. The manual **Recognition** and **Dialogue** modes can run without the classifier.

The conversation loads the specialist weights with aLoRA activation for recognition and uses width-4 beam decoding. Only an adapter-independent text prefix is eligible for key–value cache reuse. An image on the first turn has no earlier dialogue prefix to reuse.

## Evaluate predictions

Install the scoring dependencies in a separate environment. The bundled example exercises the same command used for user-supplied CSV files.

```sh
python -m pip install -r evaluation/requirements.txt
python evaluation/evaluate_primary.py evaluation/examples/reference.csv evaluation/examples/predictions.csv
```

The primary evaluator reports canonical exact match, SMILES validity and mean Tanimoto similarity with their sample counts. See `evaluation/evaluate_structural.py` and `evaluation/evaluate_attributes.py` for structural and attribute-level diagnostics.
