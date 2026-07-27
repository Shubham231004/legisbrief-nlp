# End-to-end pipeline for LegisBrief-NLP.

import json
import time
from pathlib import Path

import torch
from transformers import (
    AutoModelForSeq2SeqLM,
    AutoTokenizer
)

from similar_bill_search import (
    SimilarBillSearch
)

from structured_outputs import (
    StructuredOutputGenerator,
    normalize_text,
    select_safe_summary
)


class LegisBriefPipeline:
    def __init__(
        self,
        project_root,
        device=None
    ):
        self.project_root = Path(
            project_root
        )

        config_path = (
            self.project_root
            / "project_config.json"
        )

        with config_path.open(
            "r",
            encoding="utf-8"
        ) as file:
            project_config = json.load(
                file
            )

        self.max_source_length = int(
            project_config[
                "maximum_input_tokens"
            ]
        )

        self.max_target_length = int(
            project_config[
                "maximum_target_tokens"
            ]
        )

        generation_config_path = (
            self.project_root
            / "outputs"
            / "metrics"
            / "t5_selected_generation_config.json"
        )

        with generation_config_path.open(
            "r",
            encoding="utf-8"
        ) as file:
            self.generation_config = json.load(
                file
            )

        if device is None:
            device = (
                "cuda"
                if torch.cuda.is_available()
                else "cpu"
            )

        self.device = torch.device(
            device
        )

        model_directory = (
            self.project_root
            / "models"
            / "t5_small_legisbrief_final"
        )

        self.tokenizer = (
            AutoTokenizer.from_pretrained(
                str(model_directory)
            )
        )

        self.model = (
            AutoModelForSeq2SeqLM.from_pretrained(
                str(model_directory)
            )
        )

        self.model.config.use_cache = True

        self.model.to(
            self.device
        )

        if self.device.type == "cuda":
            self.model.half()

        else:
            self.model.float()

        self.model.eval()

        self.structured_output_generator = (
            StructuredOutputGenerator()
        )

        self.similar_bill_search = (
            SimilarBillSearch(
                artifact_directory=(
                    self.project_root
                    / "artifacts"
                    / "similarity_search"
                ),
                device=self.device.type
            )
        )

    def _build_model_input(
        self,
        title,
        bill_text
    ):
        title = normalize_text(
            title
        )

        bill_text = normalize_text(
            bill_text
        )

        if not bill_text:
            raise ValueError(
                "Bill text is required."
            )

        parts = [
            "summarize:"
        ]

        if title:
            parts.append(
                f"title: {title}"
            )

        parts.append(
            f"bill text:\n{bill_text}"
        )

        return "\n".join(
            parts
        )

    def _generation_kwargs(self):
        config = (
            self.generation_config
        )

        kwargs = {
            "max_new_tokens": int(
                config.get(
                    "max_new_tokens",
                    256
                )
            ),
            "min_new_tokens": int(
                config.get(
                    "min_new_tokens",
                    16
                )
            ),
            "num_beams": int(
                config.get(
                    "num_beams",
                    1
                )
            ),
            "do_sample": False,
            "no_repeat_ngram_size": int(
                config.get(
                    "no_repeat_ngram_size",
                    3
                )
            ),
            "repetition_penalty": float(
                config.get(
                    "repetition_penalty",
                    1.0
                )
            ),
            "pad_token_id": (
                self.tokenizer.pad_token_id
            ),
            "eos_token_id": (
                self.tokenizer.eos_token_id
            )
        }

        if kwargs["num_beams"] > 1:
            kwargs[
                "length_penalty"
            ] = float(
                config.get(
                    "length_penalty",
                    1.0
                )
            )

            kwargs[
                "early_stopping"
            ] = True

        return kwargs

    def generate_summary(
        self,
        title,
        bill_text
    ):
        input_text = (
            self._build_model_input(
                title,
                bill_text
            )
        )

        encoded_input = (
            self.tokenizer(
                input_text,
                max_length=(
                    self.max_source_length
                ),
                truncation=True,
                return_tensors="pt"
            )
        )

        encoded_input = {
            key: value.to(
                self.device
            )
            for key, value
            in encoded_input.items()
        }

        start_time = (
            time.perf_counter()
        )

        with torch.inference_mode():
            generated_ids = (
                self.model.generate(
                    **encoded_input,
                    **self._generation_kwargs()
                )
            )

        generation_seconds = (
            time.perf_counter()
            - start_time
        )

        summary = (
            self.tokenizer.decode(
                generated_ids[0],
                skip_special_tokens=True,
                clean_up_tokenization_spaces=True
            )
        )

        metadata = {
            "model_input_tokens": int(
                encoded_input[
                    "attention_mask"
                ].sum().item()
            ),
            "generated_tokens": int(
                generated_ids[0].ne(
                    self.tokenizer.pad_token_id
                ).sum().item()
            ),
            "generation_seconds": round(
                float(
                    generation_seconds
                ),
                4
            ),
            "generation_config": (
                self.generation_config.get(
                    "name",
                    "selected_notebook_4_config"
                )
            )
        }

        return summary, metadata

    def analyze_bill(
        self,
        title,
        bill_text,
        top_k=5
    ):
        generated_summary, metadata = (
            self.generate_summary(
                title,
                bill_text
            )
        )

        safe_summary, quality_metadata = (
            select_safe_summary(
                generated_summary=(
                    generated_summary
                ),
                bill_text=bill_text,
                title=title
            )
        )

        metadata.update(
            {
                "summary_source": (
                    quality_metadata[
                        "summary_source"
                    ]
                ),
                "summary_fallback_used": (
                    quality_metadata[
                        "fallback_used"
                    ]
                ),
                "summary_quality_reason": (
                    quality_metadata[
                        "fallback_reason"
                    ]
                )
            }
        )

        similar_bills = (
            self.similar_bill_search.semantic_search(
                title=title,
                summary_or_text=(
                    safe_summary
                ),
                top_k=top_k
            )
        )

        output = (
            self.structured_output_generator.create(
                title=title,
                bill_text=bill_text,
                summary=safe_summary,
                similar_bills=(
                    similar_bills
                )
            )
        )

        output[
            "generation_metadata"
        ] = metadata

        return output
