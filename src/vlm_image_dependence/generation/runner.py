"""Single-image and matched-batch generation using the paper's cached forward path."""

from pathlib import Path

from PIL import Image

from vlm_image_dependence.datasets import prompts
from vlm_image_dependence.generation.batching import generate_group, measurement_settings
from vlm_image_dependence.generation.continuation import (
    run_access_cell,
    run_schedule_matched_parity_reference,
)
from vlm_image_dependence.generation.gold_prefill import GoldTurnPrefillSession
from vlm_image_dependence.generation.inputs import _inputs, intervention_edges
from vlm_image_dependence.interventions.policies import AttentionKnockout, ImageKVSwap
from vlm_image_dependence.models.loading import load_qwen
from vlm_image_dependence.models.registry import MODELS


def audit_mask(measurement: dict, length: int, edges: dict[str, int]) -> dict[str, bool]:
    """Check the requested row groups against observed edges, including early EOS."""
    groups = measurement.get("row_group_layer_starts")
    cutoff = measurement["answer_image_access_cutoff"]
    if groups is not None:
        question, header, decode = (groups[g] is not None for g in ("question", "header", "decode"))
    else:
        question = measurement["block_question_image_access"]
        header = cutoff == 0 or measurement["blocked_layer_start"] is not None
        decode = header or cutoff is not None

    # The final output token is never fed back into the model.
    decode_reached = length > 1 and decode and (header or cutoff is None or length > cutoff)
    expected = {"question": question, "header": header, "decode": decode_reached}
    for group, selected in expected.items():
        count = edges[f"{group}_selected_edges"]
        if count < 0 or (count > 0) != selected:
            raise RuntimeError(f"{group} mask mismatch: expected selected={selected}, observed {count} edges")
    return {
        "block_question_image_access": question,
        "block_answer_image_access": header or decode,
        "answer_intervention_applied": header or decode_reached,
    }


class Runner:
    """A model, its processor and a fresh cache per measurement."""

    def __init__(self, loaded):
        self.loaded = loaded
        self.session = GoldTurnPrefillSession(model=loaded.model, tokenizer=loaded.processor.tokenizer)
        self.depth = int(loaded.provenance["num_layers"])

    @classmethod
    def load(cls, model="32b", max_visual_tokens=1280):
        """Use a pinned model in the local Hugging Face cache. No network access."""
        checkpoint = MODELS[model]
        if checkpoint.family == "internvl3":
            from vlm_image_dependence.models.internvl import load_internvl_cached

            loaded = load_internvl_cached(checkpoint, dtype="bfloat16", max_visual_tokens=max_visual_tokens)
        else:
            loaded = load_qwen(checkpoint)
            loaded.processor.image_processor.max_pixels = max_visual_tokens * 28 * 28
        return cls(loaded)

    def _prepare(self, item, mode, information, budget, image_path=None):
        with Image.open(image_path or item["image_path"]) as im:
            stage_a, prompt, reply, suffix, header = _inputs(
                self.loaded,
                im.convert("RGB"),
                item,
                prompts.question_text(item, mode),
                information,
                prompts.assistant_prefix(mode),
            )
        return dict(
            session=self.session,
            stage_a_batch=stage_a,
            templated_prompt=prompt,
            gold_reply_input_ids=reply,
            stage_b_user_and_assistant_prefix_input_ids=suffix,
            expected_num_layers=self.depth,
            max_new_tokens=budget,
            assistant_header_row_count=header,
        )

    def _record(self, item, mode, information, measurement, cell):
        if (
            cell["vision_encoder_calls"] != 0
            or not cell["turn2_transition"]["expected_prefill_cache_positions_match"]
        ):
            raise RuntimeError("The cached continuation changed the image or token positions")
        policy, _ = measurement_settings(measurement, self.depth)
        edges = intervention_edges(cell)
        flags = audit_mask(measurement, len(cell["generated_token_ids"]), edges)
        cell.update(prompts.score_continuation(cell["generated_text"], item, mode))
        return {
            **cell,
            **policy.as_record(),
            **flags,
            **edges,
            "item_id": item["item_id"],
            "image_sha256": item["image_sha256"],
            "model_id": self.loaded.provenance["model_id"],
            "decode_mode": mode,
            "information": information,
            "expected_answer": item["answer"],
            "forced_prefix_source": measurement.get("forced_prefix_source"),
            "row_group_layer_starts": measurement.get("row_group_layer_starts"),
            "blocked_layer_start": measurement.get("blocked_layer_start"),
        }

    def generate(
        self,
        item,
        intervention=AttentionKnockout(),
        *,
        mode="cot",
        information="none",
        prefix=None,
        max_new_tokens=None,
        check_parity=False,
    ):
        """Run one measurement. A prefix is teacher-forced and counts toward the cutoff."""
        swap = isinstance(intervention, ImageKVSwap)
        if not swap and not isinstance(intervention, AttentionKnockout):
            raise TypeError("Expected an AttentionKnockout or ImageKVSwap")
        if swap and (prefix is None or len(prefix) != intervention.step):
            raise ValueError("A KV swap requires the recipient prefix up to the exact swap step")
        if check_parity and (intervention != AttentionKnockout() or prefix is not None):
            raise ValueError("The native reference is for an unforced baseline")
        m = (AttentionKnockout() if swap else intervention).measurement(self.depth, item["item_id"])
        budget = max_new_tokens if max_new_tokens is not None else (512 if mode == "cot" else 24)
        args = self._prepare(item, mode, information, budget)
        extra = {}
        if swap:
            donor = self._prepare(item, mode, information, budget, Path(intervention.donor))
            extra = dict(kv_swap_donor_batch=donor["stage_a_batch"], kv_swap_step=intervention.step)
        cell = run_access_cell(
            **args,
            condition=measurement_settings(m, self.depth)[1],
            forced_prefix_token_ids=prefix,
            retain_continuation=check_parity,
            **extra,
        )
        if check_parity:
            cell["parity"] = run_schedule_matched_parity_reference(
                **{k: v for k, v in args.items() if k != "assistant_header_row_count"},
                atol=0.05,
                rtol=0.005,
                patched_continuation=cell.pop("_continuation"),
                patched_cache_digest=cell["stage_a"]["cache_digest"],
                patched_token_sha256=cell.pop("_stage_a_token_sha256"),
            )
            if not cell["parity"]["passed"]:
                raise RuntimeError("Native reference failed")
        if swap and not cell["kv_swap"]["applied"]:
            raise RuntimeError("The requested KV swap was not applied")
        if prefix is not None and cell["generated_token_ids"][: len(prefix)] != list(prefix):
            raise RuntimeError("Replay prefix mismatch")
        return self._record(item, mode, information, m, cell)

    def group(self, item, policies, *, mode="cot", information="none", sources=None, check_parity=False):
        """Matched Qwen2.5 batch of 1–4 logical cells; uses the original padding convention."""
        if not 1 <= len(policies) <= 4:
            raise ValueError("Each condition batch needs 1–4 conditions")
        if sources is None:
            sources = [None] * len(policies)
        ms = [p.measurement(self.depth, item["item_id"], s) for p, s in zip(policies, sources, strict=True)]
        forced = {(item["item_id"], s): item["prefixes"][s] for s in sources if s is not None}
        cells = generate_group(
            list(range(len(ms))),
            measurements=ms,
            n_layers=self.depth,
            parity_items=int(check_parity),
            common=self._prepare(item, mode, information, 512 if mode == "cot" else 24),
            forced_prefixes=forced or None,
        )
        for src, cell in zip(sources, cells, strict=True):
            if (
                src is not None
                and cell["generated_token_ids"][: len(item["prefixes"][src])] != item["prefixes"][src]
            ):
                raise RuntimeError("Replay prefix mismatch")
        return [
            self._record(item, mode, information, measurement, cell)
            for measurement, cell in zip(ms, cells, strict=True)
        ]
