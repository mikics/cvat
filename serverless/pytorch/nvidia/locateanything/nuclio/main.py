# Copyright (C) CVAT.ai Corporation
#
# SPDX-License-Identifier: MIT

import base64
import io
import json
import os
from collections.abc import Sequence

from model_handler import ModelHandler
from PIL import Image


class TextPromptError(Exception):
    pass


def init_context(context):
    context.logger.info("Init context...  0%")
    # LABELS_SPEC repeats the "spec" annotation of the function, see function-gpu.yaml
    context.user_data.labels = [label["name"] for label in json.loads(os.environ["LABELS_SPEC"])]
    context.user_data.model = ModelHandler(context.logger)
    context.logger.info("Init context...100%")


def handler(context, event):
    context.logger.info("Run LocateAnything model")
    data = event.body
    image = Image.open(io.BytesIO(base64.b64decode(data["image"]))).convert("RGB")

    try:
        queries = parse_text_prompts(data.get("text_prompts") or [], context.user_data.labels)
    except TextPromptError as ex:
        return context.Response(
            body=str(ex), headers={}, content_type="text/plain", status_code=400
        )

    results = [
        {"label": label, "points": box, "type": "rectangle"}
        for label, box in context.user_data.model.detect(image, queries)
    ]

    return context.Response(
        body=json.dumps(results),
        headers={},
        content_type="application/json",
        status_code=200,
    )


def parse_text_prompts(text_prompts: Sequence[str], labels: Sequence[str]) -> dict[str, str]:
    """
    Returns a mapping from a label name to the text describing the objects of the label.

    Each line of the prompts has the form "<label>: <description>" or "<label>".
    Only the labels from the prompts are searched for. Without prompts,
    all labels are searched for by their names.
    """

    queries = {}
    for line in "\n".join(text_prompts).splitlines():
        if not line.strip():
            continue

        label, _, description = (part.strip() for part in line.partition(":"))
        if label not in labels:
            raise TextPromptError(
                f"Unknown label {label!r} in the text prompt. Each line must have the form "
                f"'<label>: <description>' or '<label>', where <label> is one of: "
                + ", ".join(labels)
            )

        queries[label] = description or label

    return queries or {label: label for label in labels}
