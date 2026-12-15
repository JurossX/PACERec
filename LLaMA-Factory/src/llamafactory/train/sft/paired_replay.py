"""Memory-bounded paired replay, isolated from the legacy training path."""

import contextlib
import json
import math
import os
import random
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from .wrapper_ablation import strip_response_wrappers


def paired_ce_terms(real, zero, valid, beta, gamma, margin):
    if not beta > gamma >= 0 or margin < 0:
        raise ValueError("Paired CE requires beta > gamma >= 0 and margin >= 0.")
    active = ((margin + real.detach() - zero.detach()) > 0) & valid
    real_coefficient = (1.0 + gamma * active.float()) / (1.0 + beta)
    zero_coefficient = (beta - gamma * active.float()) / (1.0 + beta)
    values = (real + beta * zero + gamma * torch.relu(margin + real - zero)) / (1.0 + beta)
    return real_coefficient * valid, zero_coefficient * valid, values, active


class ReplayRNG:
    def __init__(self):
        self.cpu = torch.get_rng_state()
        self.cuda = torch.cuda.get_rng_state() if torch.cuda.is_initialized() else None
        self.python = random.getstate()
        self.numpy = np.random.get_state()

    def restore(self):
        torch.set_rng_state(self.cpu)
        if self.cuda is not None:
            torch.cuda.set_rng_state(self.cuda)
        random.setstate(self.python)
        np.random.set_state(self.numpy)

    @contextlib.contextmanager
    def replay(self):
        current = ReplayRNG()
        self.restore()
        try:
            yield
        finally:
            current.restore()


def clear_adapting_lora_gradients(model, global_step, max_steps, ratio):
    adapting = ratio > 0 and global_step < math.ceil(max_steps * ratio)
    if adapting:
        for name, parameter in model.named_parameters():
            if "lora_" in name:
                parameter.grad = None
    return adapting


class PairedReplayMixin:
    def _build_wrapper_free_anchor_inputs(self, replay):
        host = self._get_ranking_host_model()
        tokenizer = self.processing_class
        input_ids = replay["input_ids"]
        device = input_ids.device
        pad_token_id = getattr(tokenizer, "pad_token_id", None)
        if pad_token_id is None:
            pad_token_id = getattr(tokenizer, "eos_token_id", 0)
        pad_token_id = int(pad_token_id if pad_token_id is not None else 0)
        align_pad_token_id = self._get_align_pad_token_id()
        use_query_token = bool(getattr(self.finetuning_args, "replay_query_token", False))
        q_tid = int(host.config.replay_query_token_id) if use_query_token else None
        forbidden_ids = {int(t) for t in (getattr(host, "item_emb_id", None), getattr(host, "user_emb_id", None)) if t is not None}

        anchor_rows = []
        anchor_q_positions = []
        anchor_rstart_positions = []
        rstarts = replay["interleave_response_start_positions"].tolist()
        qposts = replay["recommendation_query_positions"].tolist()
        for row_idx, (rstart, qpos) in enumerate(zip(rstarts, qposts)):
            rstart = int(rstart)
            qpos = int(qpos)
            row_ids = input_ids[row_idx].tolist()
            if rstart < 0 or qpos < rstart or qpos >= len(row_ids):
                anchor_rows.append(row_ids[: max(rstart, 1)])
                anchor_q_positions.append(-1)
                anchor_rstart_positions.append(rstart)
                continue
            prompt_ids = row_ids[:rstart]
            if use_query_token:
                if row_ids[qpos] != q_tid:
                    raise RuntimeError(
                        f"Expected replay query token {q_tid} at row {row_idx} pos {qpos}, got {row_ids[qpos]}"
                    )
                resp_prefix_ids = row_ids[rstart:qpos]
            else:
                resp_prefix_ids = row_ids[rstart : qpos + 1]
            resp_text = tokenizer.decode(
                resp_prefix_ids, skip_special_tokens=False, clean_up_tokenization_spaces=False
            )
            clean_text = strip_response_wrappers(resp_text)
            clean_resp_ids = [int(t) for t in tokenizer.encode(clean_text, add_special_tokens=False)]
            if any(tid in forbidden_ids for tid in clean_resp_ids):
                raise RuntimeError(f"Wrapper-free anchor row {row_idx} still contains evidence placeholder tokens")
            if use_query_token:
                anchor_ids = prompt_ids + clean_resp_ids + [q_tid]
            else:
                if not clean_resp_ids:
                    raise RuntimeError(f"Wrapper-free anchor row {row_idx} stripped to empty response")
                anchor_ids = prompt_ids + clean_resp_ids
            anchor_rows.append(anchor_ids)
            anchor_q_positions.append(len(anchor_ids) - 1)
            anchor_rstart_positions.append(rstart)

        max_len = max(1, max(len(r) for r in anchor_rows))
        anchor_input_ids = torch.full((len(anchor_rows), max_len), pad_token_id, dtype=torch.long, device=device)
        anchor_attention_mask = torch.zeros_like(anchor_input_ids, dtype=torch.long, device=device)
        for row_idx, token_ids in enumerate(anchor_rows):
            t = torch.tensor(token_ids, dtype=torch.long, device=device)
            anchor_input_ids[row_idx, : len(token_ids)] = t
            mask = torch.ones_like(t, dtype=torch.long, device=device)
            if align_pad_token_id is not None:
                mask.masked_fill_(t == int(align_pad_token_id), 0)
            anchor_attention_mask[row_idx, : len(token_ids)] = mask
        anchor_query_positions = torch.tensor(anchor_q_positions, dtype=torch.long, device=device)
        anchor_rstart_tensor = torch.tensor(anchor_rstart_positions, dtype=torch.long, device=device)
        return dict(
            replay,
            input_ids=anchor_input_ids,
            attention_mask=anchor_attention_mask,
            recommendation_query_positions=anchor_query_positions,
            interleave_response_start_positions=anchor_rstart_tensor,
            strict_interleave_response_alignment=False,
            recommendation_ce_only=True,
            return_recommendation_per_example_ce=True,
        )

    def _paired_normalizer(self, valid_count):
        window = self._current_aux_window_valid_query_count
        return float(window) if window is not None and window > 0 else max(1.0, float(valid_count))

    def _paired_phase_loss(self, model, inputs):
        phase = self._paired_replay_phase
        host = self._get_ranking_host_model()
        weight = float(self.finetuning_args.full_item_ce_loss_weight)
        if phase == "both":
            outputs = None
        else:
            with self._generated_replay_generation_context(host):
                outputs = model(**inputs)
            real_count = float(outputs.recommendation_ce_valid_mask.sum().item())
            denominator = self._paired_normalizer(real_count)
        if phase == "real":
            valid = outputs.recommendation_ce_valid_mask
            if not torch.equal(valid, self._paired_zero_valid):
                raise RuntimeError("Paired replay changed the valid CE rows.")
            real = outputs.recommendation_ce_per_example
            cr, cz, values, active = paired_ce_terms(
                real, self._paired_zero_probe, valid,
                self.finetuning_args.generated_replay_paired_ce_beta,
                self.finetuning_args.generated_replay_paired_ce_gamma,
                self.finetuning_args.generated_replay_paired_ce_margin,
            )
            loss = weight * (cr * real).sum() / denominator
            for kind in ("bpr", "infonce"):
                component = getattr(outputs, f"recommendation_{kind}_loss_weighted")
                count = float(getattr(outputs, f"recommendation_{kind}_query_count") or 0)
                if component is not None and count > 0:
                    loss = loss + component * count / self._paired_normalizer(count)
            # Include the hinge constant in the reported value without retaining either graph.
            constant = weight * (values.detach() * valid - cr * real.detach() - cz * self._paired_zero_probe).sum() / denominator
            loss = loss + constant
            self._paired_zero_coefficient = cz.detach()
            self._paired_outputs = SimpleNamespace(**{
                key: value.detach() if torch.is_tensor(value) else value for key, value in outputs.items()
            })
            count = max(real_count, 1.0)
            real_rms = 0.0 if outputs.interleave_payload_rms is None else float(outputs.interleave_payload_rms)
            if not (real_rms > 0.0):
                raise RuntimeError(f"Expected positive CF payload RMS on real path, got {real_rms}")
            self._paired_metrics = {
                "paired_ce_real": float((real.detach() * valid).sum() / count),
                "paired_ce_zero": float((self._paired_zero_probe * valid).sum() / count),
                "paired_ce_gap": float(((self._paired_zero_probe - real.detach()) * valid).sum() / count),
                "paired_ce_hinge_active_rate": float(active.sum() / count),
                "paired_ce_valid_count": real_count,
                "paired_ce_loss_weighted": float(weight * (values.detach() * valid).sum() / denominator),
                "paired_payload_rms": real_rms,
            }
            self._paired_outputs.recommendation_full_item_ce_loss_weighted = loss.new_tensor(
                self._paired_metrics["paired_ce_loss_weighted"]
            )
        elif phase == "both":
            with self._generated_replay_generation_context(host):
                t_real = time.perf_counter()
                outputs = model(**inputs)
                real_fwd_sec = time.perf_counter() - t_real
                t_zero = time.perf_counter()
                zero_outputs = model(**self._paired_zero_inputs)
                zero_fwd_sec = time.perf_counter() - t_zero
            valid = outputs.recommendation_ce_valid_mask
            zero_valid = zero_outputs.recommendation_ce_valid_mask
            if not torch.equal(valid, zero_valid):
                raise RuntimeError("Paired replay two-pass changed the valid CE rows between real and zero.")
            real_count = float(valid.sum().item())
            denominator = self._paired_normalizer(real_count)
            real = outputs.recommendation_ce_per_example
            zero = zero_outputs.recommendation_ce_per_example
            cr, cz, values, active = paired_ce_terms(
                real,
                zero,
                valid,
                self.finetuning_args.generated_replay_paired_ce_beta,
                self.finetuning_args.generated_replay_paired_ce_gamma,
                self.finetuning_args.generated_replay_paired_ce_margin,
            )
            constant = weight * (values.detach() * valid - cr * real.detach() - cz * zero.detach()).sum() / denominator
            loss = weight * (cr * real + cz * zero).sum() / denominator + constant
            for kind in ("bpr", "infonce"):
                component = getattr(outputs, f"recommendation_{kind}_loss_weighted")
                count_k = float(getattr(outputs, f"recommendation_{kind}_query_count") or 0)
                if component is not None and count_k > 0:
                    loss = loss + component * count_k / self._paired_normalizer(count_k)
            count = max(real_count, 1.0)
            real_rms = 0.0 if outputs.interleave_payload_rms is None else float(outputs.interleave_payload_rms)
            if not (real_rms > 0.0):
                raise RuntimeError(f"Expected positive CF payload RMS on real path, got {real_rms}")
            anchor_rms = 0.0 if zero_outputs.interleave_payload_rms is None else float(zero_outputs.interleave_payload_rms)
            if anchor_rms != 0.0:
                raise RuntimeError(f"Expected 0.0 payload RMS on wrapper-free anchor path, got {anchor_rms}")
            self._paired_outputs = SimpleNamespace(**{
                key: value.detach() if torch.is_tensor(value) else value for key, value in outputs.items()
            })
            self._paired_metrics = {
                "paired_ce_real": float((real.detach() * valid).sum() / count),
                "paired_ce_zero": float((zero.detach() * valid).sum() / count),
                "paired_ce_gap": float(((zero.detach() - real.detach()) * valid).sum() / count),
                "paired_ce_hinge_active_rate": float(active.sum() / count),
                "paired_ce_valid_count": real_count,
                "paired_ce_loss_weighted": float(weight * (values.detach() * valid).sum() / denominator),
                "paired_payload_rms": real_rms,
                "paired_anchor_probe_max_diff": 0.0,
                "paired_zero_payload_rms": anchor_rms,
            }
            self._paired_outputs.recommendation_full_item_ce_loss_weighted = loss.new_tensor(
                self._paired_metrics["paired_ce_loss_weighted"]
            )
            self._paired_two_pass_timing = (real_fwd_sec, zero_fwd_sec)
        else:
            if not torch.equal(outputs.recommendation_ce_valid_mask, self._paired_zero_valid):
                raise RuntimeError("Zero replay changed the valid CE rows on recomputation.")
            zero = outputs.recommendation_ce_per_example
            max_diff = float((zero.detach() - self._paired_zero_probe).abs().max().item())
            self._paired_metrics["paired_anchor_probe_max_diff"] = max_diff
            torch.testing.assert_close(zero.detach(), self._paired_zero_probe, rtol=2e-3, atol=2e-4)
            loss = weight * (self._paired_zero_coefficient * zero).sum() / denominator
            anchor_rms = 0.0 if outputs.interleave_payload_rms is None else float(outputs.interleave_payload_rms)
            if anchor_rms != 0.0:
                raise RuntimeError(f"Expected 0.0 payload RMS on wrapper-free anchor path, got {anchor_rms}")
            self._paired_metrics["paired_zero_payload_rms"] = anchor_rms
        loss = self._connect_trainable_parameters_to_loss(loss, model)
        if self.args.average_tokens_across_devices:
            loss = loss * self.accelerator.num_processes
        outputs.loss = loss
        return loss, outputs

    def _paired_training_step(self, model, inputs, num_items_in_batch=None):
        if (getattr(self, "is_deepspeed_enabled", False)
                or getattr(self, "is_fsdp_enabled", False)
                or getattr(self, "use_apex", False)
                or self.args.fp16):
            raise ValueError("Paired replay v1 supports standard Trainer/DDP with bf16 or fp32 only.")
        model.train()
        inputs = self._prepare_inputs(inputs)
        if "bpr_negative_chunk_index" in inputs:
            inputs["bpr_negative_epoch"] = int(math.floor(float(self.state.epoch or 0)))
            inputs["bpr_negative_seed"] = int(self.args.seed)
        started = time.perf_counter()
        if torch.cuda.is_initialized():
            torch.cuda.reset_peak_memory_stats()
        reported = torch.zeros((), device=self.args.device)
        self._generated_replay_dual_lm_metrics = {}
        run_lm = self.finetuning_args.enable_lm_loss and self._should_run_generated_replay_lm_forward()
        interval = int(self.finetuning_args.generated_replay_lm_loss_interval)
        try:
            if run_lm:
                self._generated_replay_dual_forward_phase = "lm"
                self._generated_replay_dual_lm_loss_scale = float(interval)
                with self.accelerator.no_sync(model):
                    reported += super().training_step(model, inputs, num_items_in_batch)
                self._generated_replay_dual_forward_phase = None
            replay, statistics = self._compute_generated_replay_training_loss(model, inputs, prepare_only=True)
            replay["return_recommendation_per_example_ce"] = True
            zero_inputs = self._build_wrapper_free_anchor_inputs(replay)
            two_pass = os.environ.get("PAIRED_REPLAY_TWO_PASS", "0").strip().lower() in {"1", "true", "yes", "on"}
            if two_pass:
                self._paired_replay_phase = "both"
                self._paired_zero_inputs = zero_inputs
                self._paired_two_pass_timing = (0.0, 0.0)
                replay_started = time.perf_counter()
                reported += super().training_step(model, replay, num_items_in_batch)
                total_both_sec = time.perf_counter() - replay_started
                probe_seconds = 0.0
                real_seconds = total_both_sec
                zero_seconds = float(self._paired_two_pass_timing[1])
            else:
                rng = ReplayRNG()
                probe_started = time.perf_counter()
                host = self._get_ranking_host_model()
                with rng.replay(), torch.no_grad(), self.compute_loss_context_manager(), self._generated_replay_generation_context(host):
                    probe = self.accelerator.unwrap_model(model)(**zero_inputs)
                self._paired_zero_probe = probe.recommendation_ce_per_example.detach().clone()
                self._paired_zero_valid = probe.recommendation_ce_valid_mask.detach().clone()
                del probe
                probe_seconds = time.perf_counter() - probe_started
                self._paired_replay_phase = "real"
                replay_started = time.perf_counter()
                with self.accelerator.no_sync(model):
                    reported += super().training_step(model, replay, num_items_in_batch)
                real_seconds = time.perf_counter() - replay_started
                self._paired_replay_phase = "zero"
                replay_started = time.perf_counter()
                with rng.replay():
                    reported += super().training_step(model, zero_inputs, num_items_in_batch)
                zero_seconds = time.perf_counter() - replay_started
            outputs = self._paired_outputs
            for key, value in statistics.items():
                setattr(outputs, key, reported.new_tensor(value))
            for key, value in self._generated_replay_dual_lm_metrics.items():
                setattr(outputs, key, value)
            outputs.generated_replay_lm_forward_rate = reported.new_tensor(float(run_lm))
            outputs.generated_replay_lm_loss_scale = reported.new_tensor(float(interval if run_lm else 0))
            self._train_step_report_index += 1
            metrics = self._collect_train_step_metrics(outputs)
            metrics.update(self._collect_graph_injection_gate_metrics(model))
            self._paired_metrics.update({
                "paired_probe_seconds": probe_seconds, "paired_real_seconds": real_seconds,
                "paired_zero_seconds": zero_seconds, "paired_step_seconds": time.perf_counter() - started,
                "paired_peak_memory_gib": torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_initialized() else 0,
            })
            metrics.update(self._paired_metrics)
            self._accumulate_train_loss_components(metrics)
            for key, value in self._paired_metrics.items():
                self._train_loss_component_sums[key] += value
            self._write_train_step_loss_log(metrics, self._get_latest_train_recommendation_debug(reset=True))
            if self.is_world_process_zero():
                path = Path(self.args.output_dir) / "paired_replay_log.jsonl"
                with path.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(dict(step=self.state.global_step, **self._paired_metrics)) + "\n")
            return reported
        finally:
            self._paired_replay_phase = None
            self._paired_outputs = None
            self._paired_zero_probe = None
            self._paired_zero_valid = None
            self._paired_zero_coefficient = None
            self._paired_zero_inputs = None
            self._paired_two_pass_timing = (0.0, 0.0)
            self._generated_replay_dual_forward_phase = None
            self._generated_replay_dual_lm_metrics = {}
            self._generated_replay_dual_lm_loss_scale = 1.0
