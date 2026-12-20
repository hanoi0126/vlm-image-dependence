"""Digests of ordered paper inputs. Moving a manifest or its images is harmless."""

import hashlib
import json

# Each record includes the image hash, prompts, answers and, where applicable,
# the complete scene, frozen prefixes and donor identities.
DIGESTS = {
    "direct": "1cad00f5d4869172dcd5fe22a8ec0d9633394505c68e4ccd18e6a26dd72a443f",
    "single": "c6599e0a855ded55439c1143603ae7438c667956046ba3e79a8fd6fae5c8213c",
    "fresh": "f5c0ffba1e36369d0f91b5242df5d1d5579d0bde17166804e68baedd50d018ed",
    "followup": "2b20d788e0015688e00fede46aebe9b2bceb78a020d36ef91ee7b7abecb5fd45",
    "replay": "4f980d96f0cc560329129006eb617b3998eb720acf1280d2d271d607af77d930",
    "gqa": "4bf72515b46ee97b7f81fc44a71fbafe80a26f8a89466ab5d8aed2ef3fc85cd9",
    "tallyqa": "6ccc7029a2a66d5910e5efc1dd711ea9437d97c31021b00cd7bb45ca5278ff94",
}


def input_name(rows: list[dict]) -> str:
    def without_paths(value):
        if isinstance(value, dict):
            return {k: without_paths(v) for k, v in value.items() if k != "image_path"}
        return value

    # Sorted JSON keys preserve the recorded digests but erase the order
    # printed in multiple-choice prompts. The paper always lists A through E.
    for row in rows:
        choices = row.get("choices", {})
        if row.get("answer_type") != "integer" and list(choices) != sorted(choices):
            return "custom"
    data = json.dumps([without_paths(row) for row in rows], sort_keys=True).encode()
    digest = hashlib.sha256(data).hexdigest()
    return next((name for name, expected in DIGESTS.items() if digest == expected), "custom")
