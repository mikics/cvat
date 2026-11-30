# Copyright (C) CVAT.ai Corporation
#
# SPDX-License-Identifier: MIT

import re
from collections.abc import Mapping

import torch
from PIL import Image
from transformers import AutoModel, AutoProcessor, AutoTokenizer

# The model is downloaded here when the function is built, see function-gpu.yaml
MODEL_PATH = "/opt/nuclio/locateanything/LocateAnything-3B"

# The prompt templates and the generation settings come from the model card:
# https://huggingface.co/nvidia/LocateAnything-3B/blob/c32291ca5e996f5a7a485845b4f57a233936bba0/README.md
DETECTION_TEMPLATE = "Locate all the instances that matches the following description: {}."
GROUNDING_TEMPLATE = "Locate all the instances that match the following description: {}."
QUERY_SEPARATOR = "</c>"
GENERATION_SETTINGS = dict(
    generation_mode="hybrid",
    max_new_tokens=8192,
    temperature=0.7,
    do_sample=True,
    top_p=0.9,
    repetition_penalty=1.1,
)
# Box coordinates in the model output are integers in [0, COORDINATE_SCALE]
COORDINATE_SCALE = 1000

# The demo application (https://huggingface.co/spaces/nvidia/LocateAnything)
# downscales images to this size of the short side
MAX_SHORT_SIDE = 1024

_OUTPUT_TOKEN_PATTERN = re.compile(r"(<ref>.*?</ref>)|(<box>.*?</box>)", re.IGNORECASE | re.DOTALL)
_COORDINATE_PATTERN = re.compile(r"<\s*([0-9]+(?:\.[0-9]+)?)\s*>")


class ModelHandler:
    def __init__(self, logger):
        self.logger = logger
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.dtype = torch.bfloat16

        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
        self.processor = AutoProcessor.from_pretrained(MODEL_PATH, trust_remote_code=True)
        self.model = (
            AutoModel.from_pretrained(MODEL_PATH, torch_dtype=self.dtype, trust_remote_code=True)
            .to(self.device)
            .eval()
        )

    def detect(
        self, image: Image.Image, queries: Mapping[str, str]
    ) -> list[tuple[str, list[float]]]:
        """
        Locates the objects described by the queries, a mapping from a label name
        to the text describing the objects of the label.
        Returns a list of (label name, [x1, y1, x2, y2]) pairs in image coordinates.
        """

        # The detection template is meant for category names,
        # the grounding template for free-form descriptions.
        if all(label == query for label, query in queries.items()):
            template = DETECTION_TEMPLATE
        else:
            template = GROUNDING_TEMPLATE
        question = template.format(QUERY_SEPARATOR.join(queries.values()))

        answer = self._generate(_limit_short_side(image, MAX_SHORT_SIDE), question)

        label_by_query = {_normalize(query): label for label, query in queries.items()}
        return self._parse_boxes(answer, label_by_query, image.width, image.height)

    @torch.no_grad()
    def _generate(self, image: Image.Image, question: str) -> str:
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": question},
                ],
            }
        ]

        text = self.processor.py_apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        images, videos = self.processor.process_vision_info(messages)
        inputs = self.processor(text=[text], images=images, videos=videos, return_tensors="pt").to(
            self.device
        )

        response = self.model.generate(
            pixel_values=inputs["pixel_values"].to(self.dtype),
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            image_grid_hws=inputs.get("image_grid_hws", None),
            tokenizer=self.tokenizer,
            use_cache=True,
            verbose=False,
            **GENERATION_SETTINGS,
        )
        return response[0] if isinstance(response, tuple) else response

    def _parse_boxes(
        self, answer: str, label_by_query: Mapping[str, str], image_width: int, image_height: int
    ) -> list[tuple[str, list[float]]]:
        """
        Parses the model output, which is a sequence of <ref>query</ref> markers,
        each followed by the boxes of the objects matching the query:
        <box><x1><y1><x2><y2></box>.
        """

        single_label = next(iter(label_by_query.values())) if len(label_by_query) == 1 else None
        current_label = single_label
        results = []

        for match in _OUTPUT_TOKEN_PATTERN.finditer(answer):
            token = match.group(0)
            if token.lower().startswith("<ref>"):
                query = re.sub(r"</?ref>", "", token, flags=re.IGNORECASE)
                current_label = single_label or label_by_query.get(_normalize(query))
                if current_label is None:
                    self.logger.warn(f"Skipping the objects of an unexpected query: {query!r}")
                continue

            coordinates = [float(c) for c in _COORDINATE_PATTERN.findall(token)]
            if current_label is None or len(coordinates) != 4:
                # objects of an unknown query, or a point instead of a box
                continue

            x1, y1, x2, y2 = (
                min(max(c / COORDINATE_SCALE * size, 0), size)
                for c, size in zip(
                    coordinates, [image_width, image_height, image_width, image_height]
                )
            )
            if x1 < x2 and y1 < y2:
                results.append((current_label, [x1, y1, x2, y2]))

        return results


def _normalize(query: str) -> str:
    return query.strip().lower()


def _limit_short_side(image: Image.Image, max_short_side: int) -> Image.Image:
    short_side = min(image.size)
    if short_side <= max_short_side:
        return image

    scale = max_short_side / short_side
    return image.resize(
        (round(image.width * scale), round(image.height * scale)), Image.Resampling.BILINEAR
    )
