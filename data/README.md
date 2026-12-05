# Datasets & Manifest Governance (Section 8)

Raw audio and cached feature files are **git-ignored** (`data/raw/`, `data/features/`). Never commit raw datasets or checkpoints.

---

## Target Datasets & Official Access

| Dataset | Role | Official Links | Key Cautions |
|---|---|---|---|
| **ASVspoof 2019 LA** | Primary train / dev / eval | [Challenge](https://www.asvspoof.org/index2019.html) · [Edinburgh DataShare](https://datashare.ed.ac.uk/items/31074a11-b6f6-4e92-a4ad-07093f8c0c45) | Respect official train/dev/eval partitions and protocols. |
| **WaveFake (v1.2.0)** | Additional generator-diverse experiments | [Zenodo 5642694](https://zenodo.org/records/5642694) · [Datasheet 5270336](https://zenodo.org/records/5270336) | Primarily generated clips (104,885); verify and document how genuine reference audio (e.g., LJSpeech / JSUT) is sourced. |
| **ASVspoof 2021 DF** | Independent cross-dataset evaluation | [Challenge](https://www.asvspoof.org/index2021.html) · [Zenodo 4835108](https://zenodo.org/records/4835108) | **Do NOT use official evaluation labels to tune the model.** Not interchangeable with 2019 LA. |
| **MLAAD** *(optional)* | Multilingual generalisation | [Fraunhofer MLAAD](https://deepfake-demo.aisec.fraunhofer.de/mlaad) | Inspect documentation, real/synthetic composition, and licence checks prior to use. |

---

## Non-Negotiable Data Integrity Rules
1. **No Utterance / Speaker / Segment Leakage:** Keep all segments derived from the same `source_utterance` in the **same** split (`train`, `val`, or `test`). Never perform random segment-level splits.
2. **Manifest Schema:** Store normalized manifests in `data/manifests/` containing:
   `file_id`, `file_path`, `label`, `dataset`, `source_utterance`, `speaker`, `attack_generator`, `split`, `preprocessing_version`, `orig_sr`, `orig_duration`, `orig_channels`.
3. **Licences & Attribution:** Record dataset licences, attribution requirements, and permitted uses in `data/README.md` or `data/manifests/` before publishing results.
4. **No Overwriting Raw Audio:** Preprocessing reads from `data/raw/` without modifying original files.
