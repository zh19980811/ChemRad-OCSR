<h1 align="center">ChemRad-OCSR</h1>
<p align="center"><strong>Radiochemistry-oriented chemical structure recognition with Qwen3-VL</strong></p>
<p align="center">
  <a href="https://huggingface.co/DUTAOZHANG/ChemRad-OCSR">[🤗 Model]</a> &nbsp;
  <a href="https://huggingface.co/datasets/DUTAOZHANG/ChemRad-OCSR-Training">[🗂️ Training Data]</a> &nbsp;
  <a href="https://huggingface.co/datasets/DUTAOZHANG/ChemRad-Benchmark">[📊 Benchmark]</a> &nbsp;
  <a href="https://www.modelscope.cn/studios/zhangdutao/ChemRad-OCSR">[💬 ModelScope Demo · access required]</a> &nbsp;
  <a href="#try-the-recorded-conversation">[▶ Recorded Demo]</a> &nbsp;
  <a href="#run-live-inference">[🚀 Inference]</a>
</p>

Upload a chemical structure diagram, obtain its SMILES, and ask a follow-up question in the same conversation. ChemRad-OCSR routes structure transcription to a specialist adapter and general dialogue to the shared Qwen3-VL-4B-Instruct backbone.

For a challenging radiometal example, try the lutetium-177 DOTATATE structural formula from the LUTATHERA prescribing information. The diagram includes the labeled metal center, a DOTA chelator, and a cyclic peptide with a disulfide bond. [Structure image (JPG)](https://dailymed.nlm.nih.gov/dailymed/image.cfm?name=structure.jpg&setid=72d1a024-00b7-418a-b36e-b2cb48f2ab55) · [DailyMed source](https://dailymed.nlm.nih.gov/dailymed/drugInfo.cfm?setid=72d1a024-00b7-418a-b36e-b2cb48f2ab55)

## Architecture

[![ChemRad-OCSR training and inference. Panel a shows mixed replay and reference-guided training of the LoRA adapter. Panel b shows request routing and reuse of the dialogue prefix during specialist decoding.](docs/figures/architecture.png)](docs/figures/architecture.pdf)

**a · Training.** General and radiochemistry-related image–SMILES pairs are used to train the adapter on a frozen backbone. Alongside cross-entropy, reference-guided symbol penalties discourage next-token predictions from structural-symbol categories absent from the reference SMILES.

**b · Inference.** The router uses the current request and, for structure transcription, an image classifier to select the generation path. When aLoRA activates, specialist decoding can reuse the attention keys and values of the preceding adapter-independent text prefix. [View the vector figure (PDF)](docs/figures/architecture.pdf)

## Model comparison

| General OCSR | Radiochemistry |
| :---: | :---: |
| [![Ten-dataset macro-average. MolScribe scores 76.1%, MolSight 75.6% and ChemRad-OCSR 72.0%.](docs/figures/general10.png)](docs/figures/general10.pdf) | [![Canonical exact match on 3,704 unique structures. ChemRad-OCSR scores 67.85% and DECIMER scores 14.77%.](docs/figures/combined3704.png)](docs/figures/combined3704.pdf) |
| [Per-dataset scores](docs/figures/general10.csv) | [Correct counts and denominators](docs/figures/combined3704.csv) |

Across the ten general OCSR datasets, ChemRad-OCSR ranks third of eight models (**72.0%**), behind MolScribe (**76.1%**) and MolSight (**75.6%**). Each dataset contributes equally to the mean, calculated from the reported per-dataset percentages.

On the combined radiochemistry set, ChemRad-OCSR ranks first with **2,513/3,704** exact matches (**67.85%**), followed by DECIMER with **547/3,704** (**14.77%**). Each unique canonical isomeric SMILES contributes once after deduplication across the five component lists.

## Try the recorded conversation

In the recorded example, the user starts with a reading-comprehension question, then asks the model to transcribe this diagram.

| Input diagram | Specialist prediction |
| :---: | --- |
| <img src="demo/example.png" alt="Chemical structure diagram with a sulfur-35 label" width="160"> | <code>C(C(C(=O)O)N)[35SH]</code> |

The model reuses 148 prefix tokens on the recognition turn. Back in dialogue mode, it answers the original question and reproduces the predicted SMILES when asked. [View the recorded outputs](demo/example.json)

Replay all four turns on CPU without downloading the model weights. Run these commands from the repository root. The demo abbreviates the final two prompts for display.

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

The primary evaluator reports canonical exact match, SMILES validity and mean Tanimoto similarity with their sample counts. The [evaluation repository](https://github.com/zh19980811/chemrad-evaluation) documents the metric definitions. The [structural evaluator](evaluation/evaluate_structural.py) and [attribute evaluator](evaluation/evaluate_attributes.py) provide more detailed diagnostics.
