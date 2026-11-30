# Copyright (C) CVAT.ai Corporation
#
# SPDX-License-Identifier: MIT

from collections.abc import Sequence

import numpy as np
import torch
from PIL import Image
from transformers import Sam3Model, Sam3Processor, Sam3TrackerModel, Sam3TrackerProcessor

MODEL_ID = "facebook/sam3"
MODEL_REVISION = "3c879f39826c281e95690f02c7821c4de09afae7"

# The values used in the examples of https://huggingface.co/facebook/sam3
SCORE_THRESHOLD = 0.5
MASK_THRESHOLD = 0.5

Point = Sequence[float]
Box = Sequence[float]  # [x1, y1, x2, y2]


class ModelHandler:
    def __init__(self):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        # Sam3Model segments all instances of a concept given by a text and/or example boxes.
        self.concept_model = (
            Sam3Model.from_pretrained(MODEL_ID, revision=MODEL_REVISION).to(self.device).eval()
        )
        self.concept_processor = Sam3Processor.from_pretrained(MODEL_ID, revision=MODEL_REVISION)

        # Sam3TrackerModel segments a single object given by points and/or a box, like SAM 2.
        self.instance_model = (
            Sam3TrackerModel.from_pretrained(MODEL_ID, revision=MODEL_REVISION)
            .to(self.device)
            .eval()
        )
        self.instance_processor = Sam3TrackerProcessor.from_pretrained(
            MODEL_ID, revision=MODEL_REVISION
        )

    @torch.inference_mode()
    def segment_concepts(
        self,
        image: Image.Image,
        text_prompts: Sequence[str],
        boxes: Sequence[Box],
        pos_points: Sequence[Point],
        neg_points: Sequence[Point],
    ) -> list[tuple[np.ndarray, float]]:
        """
        Finds all instances matching each text prompt, using the boxes as positive examples.
        Points select instances: if there are positive points, only the masks containing
        at least one of them are kept, and the masks containing a negative point are removed.

        Returns a list of (mask, score) pairs, where mask is a boolean (H, W) array.
        """

        image_inputs = self.concept_processor(images=image, return_tensors="pt").to(self.device)
        vision_embeds = self.concept_model.get_vision_features(
            pixel_values=image_inputs.pixel_values
        )
        original_sizes = image_inputs["original_sizes"]

        results = []
        for text in text_prompts:
            prompt_inputs = self.concept_processor(
                text=text,
                input_boxes=[list(boxes)] if boxes else None,
                input_boxes_labels=[[1] * len(boxes)] if boxes else None,
                original_sizes=original_sizes,
                return_tensors="pt",
            ).to(self.device)
            outputs = self.concept_model(vision_embeds=vision_embeds, **prompt_inputs)
            (detections,) = self.concept_processor.post_process_instance_segmentation(
                outputs,
                threshold=SCORE_THRESHOLD,
                mask_threshold=MASK_THRESHOLD,
                target_sizes=original_sizes.tolist(),
            )

            for mask, score in zip(
                detections["masks"].cpu().numpy(), detections["scores"].tolist()
            ):
                if pos_points and not _contains_any(mask, pos_points):
                    continue
                if _contains_any(mask, neg_points):
                    continue
                results.append((mask.astype(bool), score))

        return results

    @torch.inference_mode()
    def segment_instance(
        self,
        image: Image.Image,
        box: Box | None,
        pos_points: Sequence[Point],
        neg_points: Sequence[Point],
    ) -> np.ndarray:
        """
        Segments the object indicated by the points and/or the box.
        Returns a boolean (H, W) mask.
        """

        prompts = {}
        points = [*pos_points, *neg_points]
        if points:
            # nesting levels: image, object, point
            prompts["input_points"] = [[[list(point) for point in points]]]
            prompts["input_labels"] = [[[1] * len(pos_points) + [0] * len(neg_points)]]
        if box is not None:
            # nesting levels: image, object
            prompts["input_boxes"] = [[list(box)]]

        inputs = self.instance_processor(images=image, return_tensors="pt", **prompts).to(
            self.device
        )

        # A single click is ambiguous. In this case, the model can predict several masks,
        # and its quality estimate is used to choose one. See the multimask_output description
        # in SAM3InteractiveImagePredictor.predict() of the facebookresearch/sam3 package.
        multimask_output = len(points) == 1 and box is None
        outputs = self.instance_model(**inputs, multimask_output=multimask_output)

        (masks,) = self.instance_processor.post_process_masks(
            outputs.pred_masks.cpu(), inputs["original_sizes"]
        )
        best_mask_index = int(outputs.iou_scores[0, 0].argmax())
        return masks[0, best_mask_index].numpy().astype(bool)


def _contains_any(mask: np.ndarray, points: Sequence[Point]) -> bool:
    height, width = mask.shape
    for x, y in points:
        col, row = int(x), int(y)
        if 0 <= row < height and 0 <= col < width and mask[row, col]:
            return True

    return False
