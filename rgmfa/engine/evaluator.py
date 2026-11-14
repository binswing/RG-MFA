"""Evaluation: checkpoint + config + split + corruption suite -> metrics.  Owner: TV4.

Writes runs/<id>/eval_<split>.json (clean, each family x level, seen / unseen / overall means, macro-F1)
and predictions_<split>.npz (image_id x condition -> predicted class, plus gate weights), so models can
be compared PAIRED on identical images. Uses model.eval() + torch.inference_mode().
split="test" is refused until docs/decisions.md contains the design-freeze entry.
"""


def evaluate(run_dir: str, split: str = "val", suite_path: str | None = None) -> dict:
    raise NotImplementedError
