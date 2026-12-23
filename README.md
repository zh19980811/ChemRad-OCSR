<h1 align="center">ChemRad-OCSR</h1>
<p align="center"><strong>Radiochemistry-oriented chemical structure recognition with Qwen3-VL</strong></p>
<p align="center">
  <a href="https://huggingface.co/DUTAOZHANG/ChemRad-OCSR">[🤗 Model]</a> &nbsp;
  <a href="https://huggingface.co/datasets/DUTAOZHANG/ChemRad-OCSR-Training">[🗂️ Training Data]</a> &nbsp;
  <a href="https://huggingface.co/datasets/DUTAOZHANG/ChemRad-Benchmark">[📊 Benchmark]</a> &nbsp;
  <a href="https://www.modelscope.cn/studios/zhangdutao/ChemRad-OCSR">[💬 ModelScope Demo]</a> &nbsp;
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

**v1.1.0 follow-up.** [Try the optional 640 px input](#run-live-inference) with the same adapter weights. The default command still uses the original inference settings. Both ChemRad entries below use the same checkpoint.

| General OCSR | Combined radiochemistry and long-sequence set |
| :---: | :---: |
| [![Ten-dataset macro-average. COMO 82.02%, ChemRad at 640 px 77.53%, original ChemRad 72.01%.](docs/figures/general10_followup.png)](docs/figures/general10_followup.pdf) | [![Exact match on 3,704 unique structures. ChemRad at 640 px 73.73%, original ChemRad 67.85%, COMO 11.66%.](docs/figures/combined3704_followup.png)](docs/figures/combined3704_followup.pdf) |
| [Correct counts by dataset](docs/figures/general10_counts.csv) | [Correct counts and denominators](docs/figures/combined3704_followup.csv) |

Across ten general datasets, **COMO leads at 82.02%**, followed by **ChemRad-OCSR at 640 px with 77.53%**. Direct resizing increased ChemRad's score on Staker from 51.79% to 81.50%. On the deduplicated set of 3,704 structures, ChemRad at 640 px ranked first with **2,731 correct (73.73%)**, up from 2,513 (67.85%).

### Preprocessing and COMO postprocessing

We evaluated three preprocessing options on the same 61,281 records across 17 test lists without retraining. Each column reports **canonical exact match (%)**, averaged equally over its datasets using unrounded counts. The overall mean gives one vote to each of the 17 datasets.

| Model and inference setting | General (10) | Specialist (4) | Long SMILES (3) | All (17) |
| :--- | ---: | ---: | ---: | ---: |
| ChemRad-OCSR, original | 72.01 | **72.95** | 33.89 | 65.51 |
| ChemRad-OCSR, direct resize to 640 px | 77.53 | 71.78 | **55.33** | **72.26** |
| ChemRad-OCSR, crop and resize | 76.79 | 69.94 | 52.78 | 70.94 |
| ChemRad-OCSR, crop, resize and thicken strokes | 75.96 | 69.51 | 50.00 | 69.86 |
| ChemRad-OCSR, original + COMO text processing | 72.10 | 72.45 | 33.89 | 65.44 |
| COMO, raw output | 70.93 | 17.70 | 32.67 | 51.65 |
| COMO, text processing only | 75.32 | 17.47 | 32.67 | 54.18 |
| COMO, full pipeline | **82.02** | 20.90 | 54.89 | 62.85 |

**Why keep the original setting?** Direct resizing improved Radio2746 from 2,019 to 2,090 correct, but reduced Radio95 from 56 to 51 and ChemDraw100 from 83 to 80. The four-set specialist mean fell by 1.17 percentage points. The 3,704-structure chart uses a different sample mix and weights each unique structure equally.

**What does COMO add?** In our runs of [COMO](https://doi.org/10.1186/s13321-026-01363-7) (v1.3.3), the general mean rose from 70.93% to 75.32% after text processing and reached 82.02% with the full pipeline. The latter uses predicted atom coordinates and bonds to reconstruct stereochemistry. ChemRad outputs SMILES directly, so we could apply only the text-processing stage to its predictions.

[Per-dataset counts for all eight settings](docs/figures/comparison17.csv) · [Rebuild both rankings and print the table with R](docs/figures/plot_followup.R)

<details>
<summary>Evaluation details and reproducibility</summary>

- The specialist datasets are Radio95, ChemDraw100, PubChem300 and Radio2746. The three long-sequence lists each contain 300 records and may include structures without radioactive labels. The 3,704-structure set combines Radio2746, PubChem300 and the three long-sequence lists after deduplication. It overlaps the 17 datasets and has no extra vote in the table. [Counts by source and paired changes](docs/figures/combined3704_sources.csv)
- We screened preprocessing options on 100 images each from Staker, RDKit and ACS. The full-list results include those images. These are exploratory follow-up results. Each row uses a single setting across all datasets.
- The crop variants bound pixels with grayscale values below 215, add a white margin of 4% of the longer side (at least 3 px), then resize to 640 px. The thickened variant also applies a 2 × 2 erosion to the RGB image. Only the direct resize is exposed in the CLI.
- We compared canonical isomeric SMILES with RDKit. Both models used greedy decoding, with a 384-token limit for ChemRad and a length limit of 500 for COMO. The COMO scores come from our runs on these lists. The COMO checkpoint was `final.pth` (SHA-256 `d34fbcec2223fbab1d239c596518bc9e1fbccd93bdb1610224ca12d91a97b867`).
- For the updated general ranking, we aligned MolSight's Indigo and ChemDraw predictions by image ID and verified the reference SMILES on all 5,704 matched records per dataset. This retained 5,379 and 5,288 correct predictions, respectively. The original figures below retain the reported scores based on 5,719 records per dataset. Qwen3-VL-4B denotes the Instruct backbone without the adapter.
- Run `Rscript docs/figures/plot_followup.R` from the repository root to regenerate the PNGs and PDFs from the counts. Run `Rscript docs/figures/plot_benchmarks.R` for the original figures.

</details>

<details>
<summary>Original paper comparison and figures (eight models)</summary>

| General OCSR | Radiochemistry |
| :---: | :---: |
| [![Ten-dataset macro-average. MolScribe scores 76.1%, MolSight 75.6% and ChemRad-OCSR 72.0%.](docs/figures/general10.png)](docs/figures/general10.pdf) | [![Canonical exact match on 3,704 unique structures. ChemRad-OCSR scores 67.85% and DECIMER scores 14.77%.](docs/figures/combined3704.png)](docs/figures/combined3704.pdf) |
| [Per-dataset scores](docs/figures/general10.csv) | [Correct counts and denominators](docs/figures/combined3704.csv) |

Across the ten general OCSR datasets, ChemRad-OCSR ranks third of eight models (**72.0%**), behind MolScribe (**76.1%**) and MolSight (**75.6%**). Each dataset contributes equally to the mean, calculated from the reported per-dataset percentages.

On the combined radiochemistry set, ChemRad-OCSR ranks first with **2,513/3,704** exact matches (**67.85%**), followed by DECIMER with **547/3,704** (**14.77%**). Each unique canonical isomeric SMILES contributes once after deduplication across the five component lists.

</details>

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

For the optional **640 px** follow-up setting, run

```sh
python -m inference.recognize demo/example.png --fit640
```

The default path uses the original processor bounds of 784 to 262,144 pixels. With `--fit640`, Pillow applies EXIF orientation, converts to RGB and uses Lanczos resampling to set the longer side to 640 px, scaling the shorter side proportionally with an 8 px minimum. Qwen's processor then applies its own default bounds and grid alignment. This option does not crop or pad the image. It prints the first nonempty output line.

Both commands use the same ordinary LoRA weights, transcription prompt and greedy decoding limit of 384 new tokens. The recorded conversation uses a different decoding procedure, so its prediction can differ from either command.

For multi-turn inference, launch the Streamlit app and select **Live conversation**. Ask a text question, then attach a diagram and request its SMILES. A follow-up text question can refer to the predicted string in the conversation history. **Auto** uses the request and image classifier to select the route. The manual **Recognition** and **Dialogue** modes can run without the classifier.

The conversation loads the specialist weights with aLoRA activation for recognition and uses width-4 beam decoding. Only an adapter-independent text prefix is eligible for key–value cache reuse. An image on the first turn has no earlier dialogue prefix to reuse.

## Evaluate predictions

Install the scoring dependencies in a separate environment. The bundled example exercises the same command used for user-supplied CSV files.

```sh
python -m pip install -r evaluation/requirements.txt
python evaluation/evaluate_primary.py evaluation/examples/reference.csv evaluation/examples/predictions.csv
```

The primary evaluator reports canonical exact match, SMILES validity and mean Tanimoto similarity with their sample counts. The [evaluation repository](https://github.com/zh19980811/chemrad-evaluation) documents the metric definitions. The [structural evaluator](evaluation/evaluate_structural.py) and [attribute evaluator](evaluation/evaluate_attributes.py) provide more detailed diagnostics.
