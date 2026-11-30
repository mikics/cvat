# Copyright (C) CVAT.ai Corporation
#
# SPDX-License-Identifier: MIT

import base64
import io
import json

import numpy as np
from model_handler import ModelHandler
from PIL import Image

# The spec_id of the confidence attribute in interactor results,
# see InteractionResultAttributes in cvat_sdk.auto_annotation
CONFIDENCE_ATTRIBUTE_ID = 0


def init_context(context):
    context.logger.info("Init context...  0%")
    context.user_data.model = ModelHandler()
    context.logger.info("Init context...100%")


def handler(context, event):
    context.logger.info("call handler")
    data = event.body

    image = Image.open(io.BytesIO(base64.b64decode(data["image"]))).convert("RGB")
    pos_points = data["pos_points"]
    neg_points = data["neg_points"]
    # obj_bbox lists the corners of each box: [[x1, y1], [x2, y2], ...]
    obj_bbox = data.get("obj_bbox") or []
    boxes = [[*p1, *p2] for p1, p2 in zip(obj_bbox[0::2], obj_bbox[1::2])]
    text_prompts = data.get("text_prompts") or []

    model = context.user_data.model
    if text_prompts:
        shapes = [
            _make_mask_shape(
                mask, attributes=[{"spec_id": CONFIDENCE_ATTRIBUTE_ID, "value": f"{score:.4f}"}]
            )
            for mask, score in model.segment_concepts(
                image, text_prompts, boxes, pos_points, neg_points
            )
            if mask.any()
        ]
    elif pos_points or neg_points or boxes:
        if len(boxes) > 1:
            return _error_response(context, "Without a text prompt, at most one box is supported")

        mask = model.segment_instance(image, boxes[0] if boxes else None, pos_points, neg_points)
        shapes = [_make_mask_shape(mask, attributes=[])] if mask.any() else []
    else:
        shapes = []

    return context.Response(
        body=json.dumps({"shapes": shapes}),
        headers={},
        content_type="application/json",
        status_code=200,
    )


def _make_mask_shape(mask: np.ndarray, *, attributes: list[dict]) -> dict:
    return {"type": "mask", "points": _encode_mask(mask), "attributes": attributes}


def _encode_mask(bitmap: np.ndarray) -> list[int]:
    """
    Encodes a non-empty boolean (H, W) mask in the CVAT mask format:
    run lengths of the mask cropped to its bounding box, starting with a background run,
    followed by the inclusive bounding box [x1, y1, x2, y2].
    This is the same as cvat_sdk.masks.encode_mask(bitmap).
    """
    nz_y, nz_x = bitmap.nonzero()
    x1, y1 = int(nz_x.min()), int(nz_y.min())
    x2, y2 = int(nz_x.max()) + 1, int(nz_y.max()) + 1

    flat = bitmap[y1:y2, x1:x2].ravel()
    (run_indices,) = np.diff(flat, prepend=[not flat[0]], append=[not flat[-1]]).nonzero()
    if flat[0]:
        run_lengths = np.diff(run_indices, prepend=[0])
    else:
        run_lengths = np.diff(run_indices)

    return run_lengths.tolist() + [x1, y1, x2 - 1, y2 - 1]


def _error_response(context, message: str):
    return context.Response(
        body=message,
        headers={},
        content_type="text/plain",
        status_code=400,
    )
