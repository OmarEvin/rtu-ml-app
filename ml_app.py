#!/usr/bin/env python3
"""
RTU ML App - score sensor readings with one ONNX model, using OptiML's data formats.

Each app folder holds ONE model and is configured once:

    app_folder/
    ├── model_101.onnx     the model
    ├── config.json        {"model_id", "algo_name", "inputs_model", "tag_id"} - written once
    ├── Input.json         readings only, written by the RTU before each run
    └── Output.json        scores only, written by this script

Run (once per scheduled interval):
    python3 ml_app.py app_folder/Input.json                 -> app_folder/Output.json
    python3 ml_app.py app_folder/Input.json other/Out.json
    python3 ml_app.py --config other/config.json app_folder/Input.json

Upload check (once per model):
    python3 ml_app.py --describe app_folder/model_101.onnx  -> JSON on stdout

Formats (OptiML's):
    Input.json   {"<wellid>": {"<tag>":    [[timestamp_ms, value], ...]}}   (OptiML data API)
    Output.json  {"<wellid>": {"<tag_id>": [[timestamp_ms, score], ...]}}   (OptiML predict result)
    score, 0-100: classifiers   P(class 1) x 100              high = looks like the fault pattern
                  auto-encoder  clip((1 - MAE) x 100, 0, 100)  high = looks like the training data

Exit codes
    0  every well scored; Output.json holds the scores
    1  nothing (or not everything) could be scored; Output.json holds what could be
       scored ({} if nothing) and the reason is on stderr
    2  Output.json could not be written, or bad command line - details on stderr

Requirements: Python 3.11+, numpy, onnxruntime  (see requirements.txt)
"""

import json
import math
import os
import sys
import tempfile
import time

AUTOENCODER = "auto-encoder"
CLASSIFIERS = ("random-forest", "Gradient-Boosting", "XGBoost", "Logistic-Regression",
               "Support-Vector-Machine")

DTYPES = {
    "tensor(float)": "float32",
    "tensor(double)": "float64",
    "tensor(float16)": "float16",
    "tensor(int64)": "int64",
    "tensor(int32)": "int32",
}


class RunError(Exception):
    """A problem with the configuration, the data or the model."""


def log(message):
    sys.stderr.write("[ml_app] %s\n" % message)
    sys.stderr.flush()


# ------------------------------------------------------------------------ configuration

def load_config(path):
    """config.json, written once when the model is configured in the UI."""
    try:
        with open(path) as f:
            config = json.load(f)
    except (OSError, ValueError) as e:
        raise RunError("Cannot read config %s: %s" % (path, e))
    if not isinstance(config, dict):
        raise RunError("config.json must hold a JSON object.")
    tags = config.get("inputs_model")
    if not isinstance(tags, list) or not tags:
        raise RunError("config.json has no 'inputs_model' tag list (the model's inputs, in training order).")
    config["inputs_model"] = [str(t) for t in tags]
    if config.get("tag_id") in (None, ""):
        raise RunError("config.json has no 'tag_id' (the tag that receives the scores).")
    algo = config.get("algo_name")
    if algo and algo != AUTOENCODER and algo not in CLASSIFIERS:
        raise RunError("Unknown algo_name %r in config.json; expected %s or %s."
                       % (algo, AUTOENCODER, ", ".join(CLASSIFIERS)))

    # OptiML names models model_<model_id>; "model" in config.json overrides that.
    folder = os.path.dirname(os.path.abspath(path))
    model = config.get("model") or ("model_%s.onnx" % config["model_id"] if config.get("model_id") is not None
                                    else "model.onnx")
    config["model"] = model if os.path.isabs(model) else os.path.join(folder, model)
    return config


# ------------------------------------------------------------------------ model

def load_session(model_path, threads=1):
    """One CPU thread by default, so a model never competes with the RTU's own work."""
    try:
        import onnxruntime as ort
    except ImportError as e:
        raise RunError("onnxruntime is not installed: %s" % e)
    if not os.path.isfile(model_path):
        raise RunError("Model file not found: %s" % model_path)
    options = ort.SessionOptions()
    options.intra_op_num_threads = max(1, int(threads))
    options.inter_op_num_threads = 1
    options.log_severity_level = 3
    try:
        return ort.InferenceSession(model_path, sess_options=options,
                                    providers=["CPUExecutionProvider"])
    except Exception as e:
        raise RunError("Could not load the ONNX model: %s" % e)


def input_layout(session):
    """("matrix", N) for one [rows, N] input; ("columns", N) for N one-column inputs."""
    inputs = session.get_inputs()
    if len(inputs) == 1:
        shape = inputs[0].shape
        if len(shape) != 2:
            raise RunError("Model input %r has shape %s; only table models ([rows, values]) "
                           "are supported." % (inputs[0].name, shape))
        width = shape[1]
        return "matrix", width if isinstance(width, int) else None
    for spec in inputs:
        if len(spec.shape) not in (1, 2):
            raise RunError("Model input %r has shape %s; not supported." % (spec.name, spec.shape))
    return "columns", len(inputs)


def numpy_dtype(spec):
    dtype = DTYPES.get(spec.type)
    if dtype is None:
        raise RunError("Model input %r has type %s, which is not supported." % (spec.name, spec.type))
    return dtype


def build_feeds(session, matrix):
    """matrix: float64 array [rows, tags] in inputs_model order."""
    import numpy as np
    layout, expected = input_layout(session)
    if expected is not None and expected != matrix.shape[1]:
        raise RunError("The model expects %d input tags but inputs_model has %d."
                       % (expected, matrix.shape[1]))
    specs = session.get_inputs()
    if layout == "matrix":
        return {specs[0].name: matrix.astype(numpy_dtype(specs[0]))}
    feeds = {}
    for i, spec in enumerate(specs):
        column = matrix[:, i]
        column = column.reshape(-1, 1) if len(spec.shape) == 2 else column
        feeds[spec.name] = np.ascontiguousarray(column.astype(numpy_dtype(spec)))
    return feeds


def run_model(session, matrix):
    names = [o.name for o in session.get_outputs()]
    try:
        return dict(zip(names, session.run(names, build_feeds(session, matrix))))
    except RunError:
        raise
    except Exception as e:
        raise RunError("Model run failed: %s" % e)


# ------------------------------------------------------------------------ scoring

def _probability_output(results):
    """The class-probability output of a classifier, or None."""
    import numpy as np
    for name, value in results.items():
        if isinstance(value, list) and value and isinstance(value[0], dict):
            return name                      # scikit-learn ZipMap: [{class: p}, ...]
    arrays = {n: np.asarray(v) for n, v in results.items() if not isinstance(v, list)}
    for name, array in arrays.items():
        if array.ndim == 2 and array.shape[1] >= 2 and "prob" in name.lower():
            return name
    for name, array in arrays.items():
        if array.ndim == 2 and array.shape[1] >= 2 and array.dtype.kind == "f":
            return name
    return None


def _score_output(results):
    """A single-value-per-row output (an autoencoder's anomaly score), or None."""
    import numpy as np
    preferred = [n for n in results if "anomaly" in n.lower() or "score" in n.lower()]
    for name in preferred + [n for n in results if n not in preferred]:
        value = results[name]
        if isinstance(value, list):
            continue
        array = np.asarray(value)
        if array.dtype.kind == "f" and (array.ndim == 1 or (array.ndim == 2 and array.shape[1] == 1)):
            return name
    return None


def detect_family(results, algo_name=None):
    """'classifier' or 'auto-encoder', from algo_name if set, else from the model's outputs."""
    if algo_name:
        return AUTOENCODER if algo_name == AUTOENCODER else "classifier"
    if _probability_output(results):
        return "classifier"
    if _score_output(results):
        return AUTOENCODER
    raise RunError("Cannot tell whether this model is a classifier or an autoencoder from "
                   "its outputs %s; set algo_name in config.json." % list(results))


def compute_scores(results, family):
    """OptiML's published number, 0-100, one per row."""
    import numpy as np
    if family == "classifier":
        name = _probability_output(results)
        if name is None:
            raise RunError("This classifier has no class-probability output; outputs are %s."
                           % list(results))
        value = results[name]
        if isinstance(value, list):          # ZipMap
            try:
                p1 = np.array([next(float(p) for k, p in row.items() if str(k) == "1") for row in value])
            except StopIteration:
                raise RunError("Output %r has no class 1; classes are %s." % (name, sorted(value[0])))
        else:
            p1 = np.asarray(value, dtype=float)[:, 1]
        return p1 * 100.0                    # OptiML inference_random_forest: proba[:, 1] * 100

    name = _score_output(results)
    if name is None:
        raise RunError("This autoencoder has no anomaly-score output; outputs are %s. The "
                       "ONNX graph must output the reconstruction error (MAE) per row."
                       % list(results))
    mae = np.asarray(results[name], dtype=float).reshape(-1)
    return np.clip((1.0 - mae) * 100.0, 0, 100)   # OptiML predict_probs, v2 curve


# ------------------------------------------------------------------------ data

def to_number(value):
    """Readings may be numbers or numeric strings (OptiML's data API sends both)."""
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def well_matrix(wellid, readings, tags):
    """
    One row per timestamp at which every tag has a numeric reading, in time order.
    A missing, null or non-numeric reading drops that timestamp, as OptiML drops
    incomplete rows. Tags not in inputs_model are ignored.
    """
    import numpy as np
    if not isinstance(readings, dict):
        raise RunError("Well %s: readings must be {\"<tag>\": [[timestamp_ms, value], ...]}." % wellid)
    readings = {str(k): v for k, v in readings.items()}
    missing = [t for t in tags if not readings.get(t)]
    if missing:
        raise RunError("Well %s: no readings for tag(s) %s." % (wellid, missing))

    series = []
    for tag in tags:
        points = {}
        for point in readings[tag]:
            if isinstance(point, (list, tuple)) and len(point) >= 2:
                ts, value = to_number(point[0]), to_number(point[1])
                if ts is not None and value is not None:
                    points[int(ts)] = value
        series.append(points)

    common = set(series[0])
    for points in series[1:]:
        common &= set(points)
    timestamps = sorted(common)
    if not timestamps:
        raise RunError("Well %s: data is not enough to be processed - no timestamp has a "
                       "valid reading for every tag %s." % (wellid, tags))
    return timestamps, np.array([[p[ts] for p in series] for ts in timestamps], dtype=np.float64)


# ------------------------------------------------------------------------ files

def default_output_path(input_path):
    folder, name = os.path.split(os.path.abspath(input_path))
    if "Input" in name:
        return os.path.join(folder, name.replace("Input", "Output", 1))
    stem, _ = os.path.splitext(name)
    return os.path.join(folder, stem + "_output.json")


def write_json_atomic(path, payload):
    folder = os.path.dirname(os.path.abspath(path)) or "."
    fd, tmp = tempfile.mkstemp(prefix=".tmp_", suffix=".json", dir=folder)
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(payload, f, separators=(",", ":"))
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except Exception:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise


# ------------------------------------------------------------------------ commands

def describe(model_path):
    """Upload step: confirm the model is usable and report its inputs and type."""
    report = {"model": os.path.basename(model_path)}
    try:
        import numpy as np
        session = load_session(model_path)
        layout, expected = input_layout(session)
        report.update({
            "status": "ok",
            "producer": (session.get_modelmeta().producer_name or "").strip(),
            "input_count": expected,
            "inputs": [{"name": i.name, "type": i.type, "shape": [str(d) for d in i.shape]}
                       for i in session.get_inputs()],
            "outputs": [{"name": o.name, "type": o.type, "shape": [str(d) for d in o.shape]}
                        for o in session.get_outputs()],
        })
        if expected is not None:
            family = detect_family(run_model(session, np.zeros((1, expected))))
            report["algo_family"] = family
            report["score"] = ("P(class 1) x 100: high = looks like the fault pattern"
                               if family == "classifier" else
                               "(1 - MAE) x 100: high = looks like the training data")
        print(json.dumps(report, indent=2))
        return 0
    except RunError as e:
        report.update({"status": "error", "error": str(e)})
        print(json.dumps(report, indent=2))
        return 1


def run(input_path, output_path=None, config_path=None):
    started = time.time()
    output_path = output_path or default_output_path(input_path)
    config_path = config_path or os.path.join(os.path.dirname(os.path.abspath(input_path)), "config.json")
    output, errors = {}, []

    try:
        config = load_config(config_path)
        try:
            with open(input_path) as f:
                data = json.load(f)
        except (OSError, ValueError) as e:
            raise RunError("Cannot read %s: %s" % (input_path, e))
        if not isinstance(data, dict) or not data:
            raise RunError("Input.json must be {\"<wellid>\": {\"<tag>\": [[timestamp_ms, value], ...]}}.")

        session = load_session(config["model"], config.get("threads", 1))
        tag_id = str(config["tag_id"])
        for wellid, readings in data.items():          # usually one well
            try:
                timestamps, matrix = well_matrix(wellid, readings, config["inputs_model"])
                results = run_model(session, matrix)
                scores = compute_scores(results, detect_family(results, config.get("algo_name")))
                output[str(wellid)] = {tag_id: [[ts, float(s)] for ts, s in zip(timestamps, scores)]}
            except RunError as e:
                errors.append(str(e))
    except RunError as e:
        errors.append(str(e))
    except Exception as e:  # never leave the RTU without an answer
        errors.append("Unexpected error: %s: %s" % (type(e).__name__, e))

    try:
        write_json_atomic(output_path, output)
    except Exception as e:
        log("could not write %s: %s" % (output_path, e))
        return 2

    ms = int((time.time() - started) * 1000)
    for wellid, tags in output.items():
        points = next(iter(tags.values()))
        log("well %s ok in %d ms: %d score(s), latest %.2f" % (wellid, ms, len(points), points[-1][1]))
    for error in errors:
        log("error: %s" % error)
    return 1 if errors else 0


def main(argv):
    args = argv[1:]
    if len(args) == 2 and args[0] == "--describe":
        return describe(args[1])
    config_path = None
    if len(args) >= 2 and args[0] == "--config":
        config_path, args = args[1], args[2:]
    if len(args) in (1, 2) and not args[0].startswith("-"):
        return run(args[0], args[1] if len(args) == 2 else None, config_path)
    sys.stderr.write(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv))
