"""Export the fitted v1 decision tree as plain Python if/else rules.

The app is only allowed to contain the fitted model, not fitting or
evaluation code. This script refits the exact v1 tree (same split, same
hyperparameters as outputs/v1_results.json), then writes it out as a
standalone Python function with no imports: outputs/tree_rules.py.

Copy outputs/tree_rules.py into the app repo unchanged.

Run:
    python export_tree_rules.py
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from train_decision_tree_v1 import (
    CATEGORICAL,
    DATA_ZIP,
    NUMERIC,
    RANDOM_STATE,
    TEST_SIZE,
    load_frame,
    make_pipeline,
)

ROOT = Path(__file__).resolve().parent
RESULTS_PATH = ROOT / "outputs" / "v1_results.json"
RULES_PATH = ROOT / "outputs" / "tree_rules.py"


def fit_v1():
    """Refit the v1 tree on the v1 training rows with the chosen settings."""
    results = json.loads(RESULTS_PATH.read_text())
    params = results["optimization"]["best_params"]

    frame = load_frame(DATA_ZIP)
    features = frame[NUMERIC + CATEGORICAL]
    target = frame["final_outcome"]
    x_train, x_test, y_train, y_test = train_test_split(
        features,
        target,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=target,
    )

    model = make_pipeline()
    model.set_params(**{f"tree__{key}": value for key, value in params.items()})
    model.fit(x_train, y_train)

    # Must be the same tree that was reported on the slides.
    test_accuracy = float((model.predict(x_test) == y_test).mean())
    reported = results["v1_test"]["accuracy"]
    if not math.isclose(test_accuracy, reported, abs_tol=1e-9):
        raise RuntimeError(
            f"Refit test accuracy {test_accuracy:.4f} does not match reported {reported:.4f}"
        )
    return model, frame, params, test_accuracy


def encoded_columns(model) -> list[tuple[str, str | None]]:
    """For each encoded column: (original feature, category value or None if numeric)."""
    preprocess = model.named_steps["preprocess"]
    columns: list[tuple[str, str | None]] = [(name, None) for name in NUMERIC]
    encoder = preprocess.named_transformers_["cat"]
    for feature, categories in zip(CATEGORICAL, encoder.categories_):
        for value in categories:
            columns.append((feature, str(value)))
    if len(columns) != model.named_steps["tree"].n_features_in_:
        raise RuntimeError("Encoded column count does not match the tree")
    return columns


def render(model, params: dict, test_accuracy: float) -> str:
    tree = model.named_steps["tree"]
    t = tree.tree_
    classes = [str(c) for c in tree.classes_]
    columns = encoded_columns(model)
    lines: list[str] = []

    def emit(node: int, depth: int) -> None:
        pad = "    " * depth
        left, right = int(t.children_left[node]), int(t.children_right[node])
        if left == right:  # leaf
            counts = t.value[node][0]
            label = classes[int(np.argmax(counts))]
            lines.append(f'{pad}return "{label}"')
            return
        feature, value = columns[int(t.feature[node])]
        if value is None:
            threshold = float(t.threshold[node])
            missing_left = bool(t.missing_go_to_left[node])
            # threshold=inf is sklearn's "is this value missing?" split.
            shown = 'float("inf")' if math.isinf(threshold) else repr(threshold)
            condition = f'_le(c, "{feature}", {shown}, {missing_left})'
        else:
            # One-hot split "feature=value <= 0.5" sends "not equal" to the left.
            condition = f'c.get("{feature}") != "{value}"'
        lines.append(f"{pad}if {condition}:")
        emit(left, depth + 1)
        lines.append(f"{pad}else:")
        emit(right, depth + 1)

    lines.append("def predict_outcome(c):")
    lines.append('    """Return the predicted final_outcome for one company.')
    lines.append("")
    lines.append("    c is a dict with these keys (numbers may be None when unknown):")
    for name in NUMERIC:
        lines.append(f"      {name}")
    lines.append("    and these text keys (use \"none\" for an empty SIC slot,")
    lines.append("    \"no_accounts\" when no accounts have been filed):")
    for name in CATEGORICAL:
        lines.append(f"      {name}")
    lines.append('    """')
    emit(0, 1)

    header = f'''"""Fitted v1 decision tree, exported as plain if/else rules.

GENERATED FILE - do not edit by hand.
Source: PIPAIF26_Team1_Model_v1 / export_tree_rules.py
Tree: {params["criterion"]}, max_depth={params["max_depth"]}, min_samples_leaf={params["min_samples_leaf"]}, min_samples_split={params["min_samples_split"]}
Leaves: {tree.get_n_leaves()}, depth: {tree.get_depth()}
Held-out test accuracy: {test_accuracy:.1%} (always-"active" baseline: 58.7%)

Possible outputs: {", ".join(classes)}
"""


def _le(c, name, threshold, missing_goes_left):
    """True when c[name] <= threshold. Missing values follow the fitted tree."""
    value = c.get(name)
    if value is None:
        return missing_goes_left
    value = float(value)
    if value != value:  # NaN
        return missing_goes_left
    return value <= threshold


'''
    return header + "\n".join(lines) + "\n"


def verify(model, frame: pd.DataFrame, rules_path: Path) -> None:
    """The exported rules must agree with sklearn on every row, including missing values."""
    namespace: dict = {}
    exec(compile(rules_path.read_text(), str(rules_path), "exec"), namespace)
    predict_outcome = namespace["predict_outcome"]

    features = frame[NUMERIC + CATEGORICAL].copy()
    rng = np.random.default_rng(0)
    damaged = features.copy()
    for column in NUMERIC:
        damaged.loc[rng.random(len(damaged)) < 0.25, column] = np.nan
    unknown = features.copy()
    unknown["sic_1"] = "99999"
    unknown["last_accounts_type"] = "never-seen"

    for name, block in [("real rows", features), ("random missing", damaged), ("unknown categories", unknown)]:
        expected = model.predict(block)
        records = block.astype(object).where(block.notna(), None).to_dict("records")
        got = [predict_outcome(r) for r in records]
        mismatches = int(sum(a != b for a, b in zip(expected, got)))
        print(f"  {name}: {len(records)} rows, {mismatches} mismatches")
        if mismatches:
            raise RuntimeError(f"Exported rules disagree with sklearn on {name}")


def main() -> None:
    model, frame, params, test_accuracy = fit_v1()
    print(f"Refit v1 tree: test accuracy {test_accuracy:.1%} (matches v1_results.json)")
    RULES_PATH.write_text(render(model, params, test_accuracy))
    print(f"Wrote {RULES_PATH.relative_to(ROOT)}")
    print("Checking exported rules against sklearn:")
    verify(model, frame, RULES_PATH)
    print("OK - copy outputs/tree_rules.py into the app repo.")


if __name__ == "__main__":
    main()
