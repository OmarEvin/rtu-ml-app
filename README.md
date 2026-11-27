# RTU ML App: Integration Guide

How the RTU User Module runs machine-learning models. **Each app runs one ONNX model.** Its description is written once in `config.json`. On every run, the RTU writes the recent tag readings to `Input.json`, launches `ml_app.py`, and reads the scores back from `Output.json`.

The data formats are OptiML's:

| File | Content | OptiML equivalent |
|---|---|---|
| `Input.json` | **readings only:** `{"<wellid>": {"<tag>": [[timestamp_ms, value], ...]}}` | The response of OptiML's data API |
| `Output.json` | **scores only:** `{"<wellid>": {"<tag_id>": [[timestamp_ms, score], ...]}}` | What OptiML's predict publishes (`0,<tag_id>` rows) |
| `config.json` | the model's description, written once: `model_id`, `algo_name`, `inputs_model`, `tag_id` | The predict request fields, which are fixed per model |

**Score** (0–100, OptiML's rules):
- classifiers: P(class 1) × 100, where **high = looks like the fault pattern**,
- autoencoders: `clip((1 − MAE) × 100, 0, 100)`, where **high = looks like the training data**.

| Repo file | Purpose |
|---|---|
| `ml_app.py` | The script the RTU launches. |
| `requirements.txt` | Python packages: numpy and onnxruntime. |
| `examples/classifier/`, `examples/autoencoder/` | Two complete demo app folders: model, `config.json`, `Input.json`, `Output.json`. |
| `ui_mockup.html` | Proposed UI for the module (open it in a browser). |

---

## 1. How it works

```
 CONFIGURATION (UI, once per model)                       → writes the app folder
 ┌──────────────────────────────────────────────────────────────────────────────┐
 │ 1. Upload model.onnx ─► RTU runs: python3 ml_app.py --describe <model>       │
 │                         ─► shows input count + model type (or rejects)       │
 │ 2. Input Tags:  one RTU tag per model input, in training order               │
 │ 3. Output Tag:  the RTU tag that receives the 0-100 score                    │
 │ 4. Schedule:    interval in minutes (1 / 5 / 15 / 30 / 60) + Enable         │
 │ 5. Save ─► RTU writes apps/<n>/config.json                                   │
 └──────────────────────────────────────────────────────────────────────────────┘

 EXECUTION (RTU scheduler, every interval, for each enabled app)
 ┌──────────────────────────────────────────────────────────────────────────────┐
 │ 1. RTU writes apps/<n>/Input.json  ← recent readings of the Input Tags       │
 │ 2. RTU runs   .venv/bin/python ml_app.py apps/<n>/Input.json                 │
 │ 3. Script writes apps/<n>/Output.json  ← scores                              │
 │ 4. Exit code 0: RTU writes the scores to the Output Tag                      │
 │    Exit code 1: show the stderr message in Monitor, leave the tag unchanged  │
 └──────────────────────────────────────────────────────────────────────────────┘
```

Layout on the RTU. The model file follows OptiML's `model_<model_id>` naming:

```
/opt/usermodule/
├── .venv/                       Python environment (see §2)
├── ml_app.py
└── apps/
    ├── 1/  model_101.onnx  config.json  Input.json  Output.json
    ├── 2/  model_102.onnx  config.json  Input.json  Output.json
    └── ...
```

---

## 2. Installation on the RTU (with uv)

```sh
cd /opt/usermodule
uv venv --python 3.11 .venv                        # downloads Python 3.11 if the system lacks it
uv pip install --python .venv -r requirements.txt  # numpy + onnxruntime
.venv/bin/python ml_app.py --describe apps/1/model_101.onnx   # smoke test
```

The scheduler calls the venv's Python by its **absolute path**, so no "activate" step is needed and the working directory doesn't matter:

```sh
/opt/usermodule/.venv/bin/python /opt/usermodule/ml_app.py /opt/usermodule/apps/1/Input.json
```

uv is needed only for installation. Don't use `uv run` in the scheduler: it can sync packages at run time, and it depends on the working directory.

| Platform | Status |
|---|---|
| Linux x86-64 | Supported. |
| ARM **64-bit** (`aarch64`) | Supported. |
| ARM **32-bit** (`armv7l`) | **No onnxruntime packages.** Needs a 64-bit OS. Check with `uname -m`. |
| Windows (development PCs) | Works with the Microsoft Visual C++ 2015–2022 runtime **14.40 or newer**. Older versions fail with "DLL load failed … initialization routine". |

**onnxruntime version.** `requirements.txt` pins onnxruntime **1.26.0**, which needs **Python 3.11 or newer**. It was tested on x86-64, on emulated ARM64 and on Windows. The newest release, 1.32.0, crashed on import in an *emulated* ARM64 container. Test it on the real RTU before switching:

```sh
.venv/bin/python -c "import onnxruntime; print(onnxruntime.__version__)"
```

---

## 3. Upload step: `--describe`

```sh
.venv/bin/python ml_app.py --describe apps/1/model_101.onnx
```

It prints JSON and exits with `0` if the model is usable, `1` if not:

```json
{
  "model": "model_101.onnx",
  "status": "ok",
  "producer": "skl2onnx",
  "input_count": 4,
  "inputs":  [ { "name": "X", "type": "tensor(float)", "shape": ["None", "4"] } ],
  "outputs": [ { "name": "label", "type": "tensor(int64)", "shape": ["None"] },
               { "name": "probabilities", "type": "tensor(float)", "shape": ["None", "2"] } ],
  "algo_family": "classifier",
  "score": "P(class 1) x 100: high = looks like the fault pattern"
}
```

| Field | UI use |
|---|---|
| `status` | `"error"` means reject the upload and show `error`. |
| `input_count` | How many Input Tags the user must map. |
| `algo_family` | `classifier` or `auto-encoder`. Show `score` next to the model so users know what a high number means. |

---

## 4. `config.json` (written once, when the app is saved in the UI)

```json
{
  "model_id": 101,
  "algo_name": "random-forest",
  "inputs_model": ["504", "512", "513", "507"],
  "tag_id": 9999
}
```

| Field | Required | Meaning |
|---|---|---|
| `inputs_model` | yes | The model's input tags, **in training order**. |
| `tag_id` | yes | The output tag that receives the scores. It becomes the key in `Output.json`. |
| `model_id` | no | OptiML's model id. The model file is then `model_<model_id>.onnx` in the same folder. |
| `model` | no | The model file path, if it isn't `model_<model_id>.onnx`. Relative paths are resolved from the config's folder. |
| `algo_name` | no | `auto-encoder`, or one of `random-forest`, `Gradient-Boosting`, `XGBoost`, `Logistic-Regression`, `Support-Vector-Machine`. If omitted, the type is detected from the model. |
| `threads` | no | CPU threads for the model. Default 1. |

The script looks for `config.json` in the same folder as `Input.json`. Another location can be given with `--config <path>` before the Input path.

---

## 5. `Input.json` (written by the RTU before each run): readings only

```json
{
  "4377": {
    "504": [[1783903980000, 48.2],   [1783904040000, 52.0],   [1783904100000, 58.0]],
    "512": [[1783903980000, 1203.0], [1783904040000, 1198.0], [1783904100000, 1203.0]],
    "513": [[1783903980000, 236.5],  [1783904040000, 238.0],  [1783904100000, 236.5]],
    "507": [[1783903980000, 0.041],  [1783904040000, 0.038],  [1783904100000, 0.046]]
  }
}
```

This is exactly the shape of OptiML's data API response: well id, then tag, then `[timestamp_ms, value]` pairs.

- **One model row per timestamp** where *every* tag in `inputs_model` has a numeric reading. Rows come out in time order.
- **A missing reading, `null` or a non-numeric value drops that timestamp.** This is how the RTU excludes bad-quality readings. Numeric strings such as `"1203.0"` are accepted.
- **How many readings to send** is the RTU's choice:
  - **one per tag** gives one score,
  - **a window** (OptiML's predict uses 6 hours) gives one score per timestamp.
- **Usually there's one well.** If several are present, each is scored separately.
- Tags not in `inputs_model` are ignored.

---

## 6. `Output.json` (written by the script): scores only

Real output from `examples/classifier`:

```json
{"4377":{"9999":[[1783903980000,0.0],[1783904040000,99.99997019767761],[1783904100000,98.33330512046814]]}}
```

It uses the same shape as the input, with `tag_id` in place of the input tags. These are the rows OptiML's predict publishes over MQTT (`0,9999` then `timestamp,score`).

**Exit codes and what the RTU does**

| Exit code | `Output.json` | RTU action |
|---|---|---|
| `0` | every well's scores | Write the scores to tag `tag_id`: the **latest** point as the live value, or every point if the historian accepts timestamped values. |
| `1` | `{}`, or only the wells that could be scored | Show the **stderr** message in Monitor. Keep the Output Tag unchanged for the wells that are missing. |
| `2` | not written | Bad command line, or the file couldn't be written. Check stderr. |
| timeout | — | Kill the process and treat it as an error. 30 seconds is plenty; a run takes about 0.3 s on a PC. |

**stderr** holds one line per well (`[ml_app] well 4377 ok in 279 ms: 3 score(s), latest 98.33`) and one line per error (`[ml_app] error: Well 4377: no readings for tag(s) ['513'].`). Errors are reported only on stderr, so that `Output.json` stays pure data. The RTU should capture stderr for its Monitor view.

`Output.json` is written **atomically** (temp file, then rename), so the RTU never reads half a file.

---

## 7. What a model must look like

- **Format:** ONNX, converted from scikit-learn (`skl2onnx`), XGBoost (`onnxmltools`) or TensorFlow/Keras (`tf2onnx`).
- **Input:** one row per timestamp, one value per tag in `inputs_model`.
- **Preprocessing must be inside the model.** Readings go in raw, so convert the scaler together with the model, for example a scikit-learn `Pipeline(StandardScaler, Classifier)`.
- **Classifiers:** two classes, with class `1` being the pattern of interest, as in OptiML training. The probability of class 1 is read from a `[rows, 2]` probability tensor or from scikit-learn's per-class map. Only class 1 is read: some tree-model conversions return `[-p, p]`, and class 1 is correct either way.
- **Autoencoders:** the graph must output the **reconstruction error (MAE) per row**, for example as `anomaly_score`, computed on the scaled values inside the graph.
- **No history-based features.** OptiML models trained with rolling, delta or slope features (`feature_config`) aren't supported yet. Raw-tag models are fine.

---

## 8. Scheduling notes for the RTU

- **Don't overlap runs.** If an app's previous run is still going when the next interval arrives, skip that tick.
- **Write `Input.json` atomically:** write a temp file, then rename it.
- **Run apps one after another.** On a small RTU, running them in sequence keeps CPU and memory low.
- **Python start-up** takes a large share of each run. Measure it on the RTU before scheduling many apps every minute.
