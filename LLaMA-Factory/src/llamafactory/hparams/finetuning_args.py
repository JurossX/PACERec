# Copyright 2025 the LlamaFactory team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import math
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Literal, Optional


@dataclass
class FreezeArguments:
    r"""
    Arguments pertaining to the freeze (partial-parameter) training.
    """

    freeze_trainable_layers: int = field(
        default=2,
        metadata={
            "help": (
                "The number of trainable layers for freeze (partial-parameter) fine-tuning. "
                "Positive numbers mean the last n layers are set as trainable, "
                "negative numbers mean the first n layers are set as trainable."
            )
        },
    )
    freeze_trainable_modules: str = field(
        default="all",
        metadata={
            "help": (
                "Name(s) of trainable modules for freeze (partial-parameter) fine-tuning. "
                "Use commas to separate multiple modules. "
                "Use `all` to specify all the available modules."
            )
        },
    )
    freeze_extra_modules: Optional[str] = field(
        default=None,
        metadata={
            "help": (
                "Name(s) of modules apart from hidden layers to be set as trainable "
                "for freeze (partial-parameter) fine-tuning. "
                "Use commas to separate multiple modules."
            )
        },
    )


@dataclass
class LoraArguments:
    r"""
    Arguments pertaining to the LoRA training.
    """

    additional_target: Optional[str] = field(
        default=None,
        metadata={
            "help": (
                "Name(s) of modules apart from LoRA layers to be set as trainable "
                "and saved in the final checkpoint. "
                "Use commas to separate multiple modules."
            )
        },
    )
    lora_alpha: Optional[int] = field(
        default=None,
        metadata={"help": "The scale factor for LoRA fine-tuning (default: lora_rank * 2)."},
    )
    lora_dropout: float = field(
        default=0.0,
        metadata={"help": "Dropout rate for the LoRA fine-tuning."},
    )
    lora_rank: int = field(
        default=8,
        metadata={"help": "The intrinsic dimension for LoRA fine-tuning."},
    )
    lora_target: str = field(
        default="all",
        metadata={
            "help": (
                "Name(s) of target modules to apply LoRA. "
                "Use commas to separate multiple modules. "
                "Use `all` to specify all the linear modules."
            )
        },
    )
    loraplus_lr_ratio: Optional[float] = field(
        default=None,
        metadata={"help": "LoRA plus learning rate ratio (lr_B / lr_A)."},
    )
    loraplus_lr_embedding: float = field(
        default=1e-6,
        metadata={"help": "LoRA plus learning rate for lora embedding layers."},
    )
    lora_learning_rate: Optional[float] = field(
        default=None,
        metadata={"help": "Independent learning rate for trainable LoRA parameters."},
    )
    collab_proj_learning_rate: Optional[float] = field(
        default=None,
        metadata={"help": "Independent learning rate for trainable collab_proj parameters."},
    )
    collab_proj_arch: Optional[Literal["legacy", "ln_rms", "linear_ln", "linear_ln_rms_4tok", "linear_ln_rms_8tok", "linear_ln_rms_1tok_repeat4_gated"]] = None
    collab_warmstart_path: Optional[str] = None
    cf_backend: Optional[Literal["lightgcn", "bert4rec", "sasrec"]] = None
    cf_embeddings_path: Optional[str] = None
    cf_embeddings_sha256: Optional[str] = None
    sasrec_gate: Optional[bool] = None
    sasrec_evidence_mode: Optional[Literal["table", "sequence", "own_state"]] = None
    interleave_lora_freeze_ratio: float = 0.0
    generated_replay_paired_ce: bool = False
    generated_replay_paired_ce_beta: float = 0.5
    generated_replay_paired_ce_gamma: float = 0.1
    generated_replay_paired_ce_margin: float = 0.05
    recommendation_eval_payload_override: Optional[Literal["zero", "shuffle"]] = None
    recommendation_eval_evidence_intervention: Literal[
        "correct", "none", "wrong_step1_item", "wrong_step2_user", "step1_only", "step2_only"
    ] = "correct"
    recommendation_eval_evidence_seed: int = 42
    use_rslora: bool = field(
        default=False,
        metadata={"help": "Whether or not to use the rank stabilization scaling factor for LoRA layer."},
    )
    use_dora: bool = field(
        default=False,
        metadata={"help": "Whether or not to use the weight-decomposed lora method (DoRA)."},
    )
    pissa_init: bool = field(
        default=False,
        metadata={"help": "Whether or not to initialize a PiSSA adapter."},
    )
    pissa_iter: int = field(
        default=16,
        metadata={"help": "The number of iteration steps performed by FSVD in PiSSA. Use -1 to disable it."},
    )
    pissa_convert: bool = field(
        default=False,
        metadata={"help": "Whether or not to convert the PiSSA adapter to a normal LoRA adapter."},
    )
    create_new_adapter: bool = field(
        default=False,
        metadata={"help": "Whether or not to create a new adapter with randomly initialized weight."},
    )


@dataclass
class RLHFArguments:
    r"""
    Arguments pertaining to the PPO, DPO and KTO training.
    """

    pref_beta: float = field(
        default=0.1,
        metadata={"help": "The beta parameter in the preference loss."},
    )
    pref_ftx: float = field(
        default=0.0,
        metadata={"help": "The supervised fine-tuning loss coefficient in DPO training."},
    )
    pref_loss: Literal["sigmoid", "hinge", "ipo", "kto_pair", "orpo", "simpo"] = field(
        default="sigmoid",
        metadata={"help": "The type of DPO loss to use."},
    )
    dpo_label_smoothing: float = field(
        default=0.0,
        metadata={"help": "The robust DPO label smoothing parameter in cDPO that should be between 0 and 0.5."},
    )
    kto_chosen_weight: float = field(
        default=1.0,
        metadata={"help": "The weight factor of the desirable losses in KTO training."},
    )
    kto_rejected_weight: float = field(
        default=1.0,
        metadata={"help": "The weight factor of the undesirable losses in KTO training."},
    )
    simpo_gamma: float = field(
        default=0.5,
        metadata={"help": "The target reward margin term in SimPO loss."},
    )
    ppo_buffer_size: int = field(
        default=1,
        metadata={"help": "The number of mini-batches to make experience buffer in a PPO optimization step."},
    )
    ppo_epochs: int = field(
        default=4,
        metadata={"help": "The number of epochs to perform in a PPO optimization step."},
    )
    ppo_score_norm: bool = field(
        default=False,
        metadata={"help": "Use score normalization in PPO training."},
    )
    ppo_target: float = field(
        default=6.0,
        metadata={"help": "Target KL value for adaptive KL control in PPO training."},
    )
    ppo_whiten_rewards: bool = field(
        default=False,
        metadata={"help": "Whiten the rewards before compute advantages in PPO training."},
    )
    ref_model: Optional[str] = field(
        default=None,
        metadata={"help": "Path to the reference model used for the PPO or DPO training."},
    )
    ref_model_adapters: Optional[str] = field(
        default=None,
        metadata={"help": "Path to the adapters of the reference model."},
    )
    ref_model_quantization_bit: Optional[int] = field(
        default=None,
        metadata={"help": "The number of bits to quantize the reference model."},
    )
    reward_model: Optional[str] = field(
        default=None,
        metadata={"help": "Path to the reward model used for the PPO training."},
    )
    reward_model_adapters: Optional[str] = field(
        default=None,
        metadata={"help": "Path to the adapters of the reward model."},
    )
    reward_model_quantization_bit: Optional[int] = field(
        default=None,
        metadata={"help": "The number of bits to quantize the reward model."},
    )
    reward_model_type: Literal["lora", "full", "api"] = field(
        default="lora",
        metadata={"help": "The type of the reward model in PPO training. Lora model only supports lora training."},
    )


@dataclass
class GaloreArguments:
    r"""
    Arguments pertaining to the GaLore algorithm.
    """

    use_galore: bool = field(
        default=False,
        metadata={"help": "Whether or not to use the gradient low-Rank projection (GaLore)."},
    )
    galore_target: str = field(
        default="all",
        metadata={
            "help": (
                "Name(s) of modules to apply GaLore. Use commas to separate multiple modules. "
                "Use `all` to specify all the linear modules."
            )
        },
    )
    galore_rank: int = field(
        default=16,
        metadata={"help": "The rank of GaLore gradients."},
    )
    galore_update_interval: int = field(
        default=200,
        metadata={"help": "Number of steps to update the GaLore projection."},
    )
    galore_scale: float = field(
        default=2.0,
        metadata={"help": "GaLore scaling coefficient."},
    )
    galore_proj_type: Literal["std", "reverse_std", "right", "left", "full"] = field(
        default="std",
        metadata={"help": "Type of GaLore projection."},
    )
    galore_layerwise: bool = field(
        default=False,
        metadata={"help": "Whether or not to enable layer-wise update to further save memory."},
    )


@dataclass
class ApolloArguments:
    r"""
    Arguments pertaining to the APOLLO algorithm.
    """

    use_apollo: bool = field(
        default=False,
        metadata={"help": "Whether or not to use the APOLLO optimizer."},
    )
    apollo_target: str = field(
        default="all",
        metadata={
            "help": (
                "Name(s) of modules to apply APOLLO. Use commas to separate multiple modules. "
                "Use `all` to specify all the linear modules."
            )
        },
    )
    apollo_rank: int = field(
        default=16,
        metadata={"help": "The rank of APOLLO gradients."},
    )
    apollo_update_interval: int = field(
        default=200,
        metadata={"help": "Number of steps to update the APOLLO projection."},
    )
    apollo_scale: float = field(
        default=32.0,
        metadata={"help": "APOLLO scaling coefficient."},
    )
    apollo_proj: Literal["svd", "random"] = field(
        default="random",
        metadata={"help": "Type of APOLLO low-rank projection algorithm (svd or random)."},
    )
    apollo_proj_type: Literal["std", "right", "left"] = field(
        default="std",
        metadata={"help": "Type of APOLLO projection."},
    )
    apollo_scale_type: Literal["channel", "tensor"] = field(
        default="channel",
        metadata={"help": "Type of APOLLO scaling (channel or tensor)."},
    )
    apollo_layerwise: bool = field(
        default=False,
        metadata={"help": "Whether or not to enable layer-wise update to further save memory."},
    )
    apollo_scale_front: bool = field(
        default=False,
        metadata={"help": "Whether or not to use the norm-growth limiter in front of gradient scaling."},
    )


@dataclass
class BAdamArgument:
    r"""
    Arguments pertaining to the BAdam optimizer.
    """

    use_badam: bool = field(
        default=False,
        metadata={"help": "Whether or not to use the BAdam optimizer."},
    )
    badam_mode: Literal["layer", "ratio"] = field(
        default="layer",
        metadata={"help": "Whether to use layer-wise or ratio-wise BAdam optimizer."},
    )
    badam_start_block: Optional[int] = field(
        default=None,
        metadata={"help": "The starting block index for layer-wise BAdam."},
    )
    badam_switch_mode: Optional[Literal["ascending", "descending", "random", "fixed"]] = field(
        default="ascending",
        metadata={"help": "the strategy of picking block to update for layer-wise BAdam."},
    )
    badam_switch_interval: Optional[int] = field(
        default=50,
        metadata={
            "help": "Number of steps to update the block for layer-wise BAdam. Use -1 to disable the block update."
        },
    )
    badam_update_ratio: float = field(
        default=0.05,
        metadata={"help": "The ratio of the update for ratio-wise BAdam."},
    )
    badam_mask_mode: Literal["adjacent", "scatter"] = field(
        default="adjacent",
        metadata={
            "help": (
                "The mode of the mask for BAdam optimizer. "
                "`adjacent` means that the trainable parameters are adjacent to each other, "
                "`scatter` means that trainable parameters are randomly choosed from the weight."
            )
        },
    )
    badam_verbose: int = field(
        default=0,
        metadata={
            "help": (
                "The verbosity level of BAdam optimizer. "
                "0 for no print, 1 for print the block prefix, 2 for print trainable parameters."
            )
        },
    )


@dataclass
class SwanLabArguments:
    use_swanlab: bool = field(
        default=False,
        metadata={"help": "Whether or not to use the SwanLab (an experiment tracking and visualization tool)."},
    )
    swanlab_project: str = field(
        default="llamafactory",
        metadata={"help": "The project name in SwanLab."},
    )
    swanlab_workspace: str = field(
        default=None,
        metadata={"help": "The workspace name in SwanLab."},
    )
    swanlab_run_name: str = field(
        default=None,
        metadata={"help": "The experiment name in SwanLab."},
    )
    swanlab_mode: Literal["cloud", "local"] = field(
        default="cloud",
        metadata={"help": "The mode of SwanLab."},
    )
    swanlab_api_key: str = field(
        default=None,
        metadata={"help": "The API key for SwanLab."},
    )


@dataclass
class FinetuningArguments(
    FreezeArguments, LoraArguments, RLHFArguments, GaloreArguments, ApolloArguments, BAdamArgument, SwanLabArguments
):
    r"""
    Arguments pertaining to which techniques we are going to fine-tuning with.
    """

    pure_bf16: bool = field(
        default=False,
        metadata={"help": "Whether or not to train model in purely bf16 precision (without AMP)."},
    )
    stage: Literal["pt", "sft", "rm", "ppo", "dpo", "kto"] = field(
        default="sft",
        metadata={"help": "Which stage will be performed in training."},
    )
    finetuning_type: Literal["lora", "freeze", "full"] = field(
        default="lora",
        metadata={"help": "Which fine-tuning method to use."},
    )
    use_llama_pro: bool = field(
        default=False,
        metadata={"help": "Whether or not to make only the parameters in the expanded blocks trainable."},
    )
    use_adam_mini: bool = field(
        default=False,
        metadata={"help": "Whether or not to use the Adam-mini optimizer."},
    )
    freeze_vision_tower: bool = field(
        default=True,
        metadata={"help": "Whether ot not to freeze vision tower in MLLM training."},
    )
    freeze_multi_modal_projector: bool = field(
        default=True,
        metadata={"help": "Whether or not to freeze the multi modal projector in MLLM training."},
    )
    train_mm_proj_only: bool = field(
        default=False,
        metadata={"help": "Whether or not to train the multimodal projector for MLLM only."},
    )
    compute_accuracy: bool = field(
        default=False,
        metadata={"help": "Whether or not to compute the token-level accuracy at evaluation."},
    )
    disable_shuffling: bool = field(
        default=False,
        metadata={"help": "Whether or not to disable the shuffling of the training set."},
    )
    plot_loss: bool = field(
        default=False,
        metadata={"help": "Whether or not to save the training loss curves."},
    )
    include_effective_tokens_per_second: bool = field(
        default=False,
        metadata={"help": "Whether or not to compute effective tokens per second."},
    )
    enable_recommendation_train: bool = field(
        default=False,
        metadata={"help": "Whether or not to enable recommendation losses during training."},
    )
    enable_recommendation_eval: bool = field(
        default=False,
        metadata={"help": "Whether or not to export and evaluate recommendation ranking top-k results."},
    )
    enable_bpr_loss: bool = field(
        default=False,
        metadata={"help": "Whether or not to optimize the sampled BPR recommendation loss."},
    )
    enable_full_item_ce_loss: bool = field(
        default=False,
        metadata={"help": "Whether or not to optimize cross entropy over the full item table."},
    )
    enable_infonce_loss: bool = field(
        default=False,
        metadata={"help": "Whether or not to optimize the user-side InfoNCE auxiliary loss."},
    )
    contrastive_loss_mode: Literal["original", "evidence_aware"] = field(
        default="original", metadata={"help": "Keep original CL, or add a wrong-Evidence query to its denominator."},
    )
    evidence_contrastive_scope: Literal["item_and_user", "item_only", "user_only"] = field(
        default="item_and_user", metadata={"help": "Evidence payload kinds corrupted in the negative replay."},
    )
    evidence_contrastive_interval: int = field(
        default=1, metadata={"help": "Pair Evidence every N optimizer updates; other updates retain original CL."},
    )
    generated_replay_trajectory_source: Optional[str] = field(
        default=None, metadata={"help": "Explicit immutable Stage1 token cache to import for controlled loss experiments."},
    )
    generated_replay_trajectory_source_sha256: Optional[str] = field(
        default=None, metadata={"help": "Required SHA256 of the source manifest; import never regenerates trajectories."},
    )
    recommendation_eval_query_source: Literal["generated", "teacher_forced_label"] = field(
        default="generated",
        metadata={"help": "Query hidden source for recommendation ranking eval. Use `generated` for normal eval or `teacher_forced_label` for diagnostics."},
    )
    recommendation_eval_query_failure_policy: Literal["zero", "exclude"] = field(
        default="zero",
        metadata={"help": "Ranking metric denominator: zero counts missing queries as misses; exclude scores valid queries only."},
    )
    recommendation_eval_predictions_path: Optional[str] = field(
        default=None,
        metadata={"help": "Replay saved generated_predictions.jsonl token IDs without generating again. "
                  "Standalone ranking evaluation only; prompts, targets and tokenizer must match."},
    )
    recommendation_train_query_source: Literal["teacher_forced_label", "generated_replay"] = field(
        default="teacher_forced_label",
        metadata={
            "help": "Query hidden source for recommendation training. `teacher_forced_label` uses the label answer; "
            "`generated_replay` first generates CoT from the prompt, replays prompt+generated tokens, and uses the "
            "configured query anchor hidden state. When LM loss is enabled, label-based LM loss and generated-replay "
            "recommendation loss use separate forwards; the LM forward frequency is controlled by "
            "`generated_replay_lm_loss_interval`."
        },
    )
    generated_replay_lm_loss_interval: int = field(
        default=1,
        metadata={
            "help": "Run the teacher-forced LM forward once every N optimizer steps in generated-replay dual-forward "
            "training. The applied LM loss is multiplied by N to preserve its expected weight."
        },
    )
    generated_cot_replay_cache: bool = field(
        default=True,
        metadata={"help": "Whether to cache generated CoT replay token sequences in memory during rec-only training."},
    )
    generated_replay_trajectory_mode: Literal["online", "stage1_once", "checkpoint_once"] = field(
        default="online", metadata={"help": "Online generation, or immutable Stage1-initialized token trajectories."},
    )
    generated_replay_trajectory_dir: Optional[str] = field(
        default=None, metadata={"help": "Directory of the verified static training trajectory cache."},
    )
    generated_replay_prepare_only: bool = field(
        default=False, metadata={"help": "Generate the full static trajectory cache without optimizer updates."},
    )
    generated_replay_refresh_checkpoint: Optional[str] = field(
        default=None, metadata={"help": "Full epoch checkpoint used to regenerate trajectories before resuming training."},
    )
    per_device_generated_replay_batch_size: int = field(
        default=1,
        metadata={
            "help": "Per-device generation micro-batch size used only by generated-replay recommendation training."
        },
    )
    generated_replay_generation_batch_size: Optional[int] = field(
        default=None,
        metadata={
            "help": "Deprecated alias of `per_device_generated_replay_batch_size` kept for historical configs."
        },
    )
    generated_replay_batch_across_accumulation: bool = field(
        default=False,
        metadata={"help": "Generate the current optimizer window together, then replay its original microbatches."},
    )
    generated_replay_decode_backend: Literal["eager", "cuda_graph"] = field(
        default="eager",
        metadata={"help": "Generation-only single-token decoder backend; CUDA graphs use fixed hybrid-cache buffers."},
    )
    generated_replay_fast_wrapper_scan: bool = field(
        default=False,
        metadata={
            "help": "Whether generated-replay decoding checks only a short token tail before parsing a full wrapper."
        },
    )
    generated_replay_early_stop_on_query: bool = field(
        default=False,
        metadata={
            "help": "Whether generated-replay generation suppresses EOS until the configured query anchor is valid "
            "and then stops each row immediately."
        },
    )
    generated_replay_shared_token_readback: bool = field(
        default=True,
        metadata={"help": "Share incremental token CPU transfers across query and interleave generation processors."},
    )
    gradient_monitor_steps: int = field(
        default=0,
        metadata={"help": "Collect module gradient norms every N optimizer steps, plus first/final steps. 0 follows logging_steps."},
    )
    generated_replay_query_retry_max_new_tokens: int = field(
        default=1536,
        metadata={
            "help": "Maximum new tokens for the per-row retry when query-aware generated replay does not build a "
            "valid query anchor in the initial generation."
        },
    )
    generated_replay_require_query_anchor: bool = field(
        default=True,
        metadata={
            "help": "Whether query-aware generated replay fails fast instead of silently training without a query "
            "after its retry is exhausted."
        },
    )
    generated_replay_debug_max_steps: int = field(
        default=-1,
        metadata={
            "help": "Maximum generated-replay training steps with detailed generation debug output; -1 is unlimited."
        },
    )
    generated_replay_query_hidden_cache: bool = field(
        default=False,
        metadata={
            "help": "Whether to cache generated-replay/full-replay query hidden states in memory. It is only effective "
            "when LM loss is disabled, LLM LoRA is frozen, and graph injection is disabled."
        },
    )
    recommendation_query_anchor: Literal["eos", "step3_item_name_end", "step3_item_emb"] = field(
        default="eos",
        metadata={
            "help": "Token position used to build recommendation query embeddings. Use `eos` for the legacy "
            "behavior, `step3_item_name_end` for the closing `>` of Step 3's opening `<item_name>` tag, or "
            "`step3_item_emb` for the framework-owned learnable token after Step 3's item name."
        },
    )
    replay_query_token: bool = False
    enable_step3_query_token: bool = field(
        default=False,
        metadata={"help": "Whether Step 3's <|item_emb|> position uses the independent query readout token."},
    )
    train_step3_query_token: bool = field(
        default=False,
        metadata={"help": "Whether to update the independent Step 3 query readout token."},
    )
    bpr_loss_weight: float = field(
        default=0.0,
        metadata={"help": "Weight of the sampled BPR loss added to the training objective."},
    )
    lm_loss_weight: float = field(
        default=1.0,
        metadata={"help": "Weight of the causal language-model loss added to the training objective."},
    )
    enable_segt_train: bool = field(
        default=False,
        metadata={"help": "Whether to enable the item semantic embedding grounding/alignment training objective."},
    )
    segt_llm_item_embs_path: Optional[str] = field(
        default=None,
        metadata={"help": "Path to frozen LLM-compressed item embeddings used as SEGT recognition targets."},
    )
    segt_infonce_temperature: float = field(
        default=0.07,
        metadata={"help": "Temperature applied to SEGT student-to-teacher InfoNCE logits."},
    )
    segt_cos_loss_weight: float = field(
        default=0.1,
        metadata={"help": "Weight of cosine distillation inside the SEGT recognition loss."},
    )
    segt_recognition_loss_weight: float = field(
        default=1.0,
        metadata={"help": "Weight of the SEGT recognition loss added to the training objective."},
    )
    segt_category_loss_weight: float = field(
        default=1.0,
        metadata={"help": "Weight of the SEGT MovieLens category BCE loss added to the training objective."},
    )
    full_item_ce_loss_weight: float = field(
        default=0.0,
        metadata={"help": "Weight of the full-item cross-entropy recommendation loss."},
    )
    full_item_ce_temperature: float = field(
        default=0.07,
        metadata={"help": "Temperature applied to normalized full-item CE logits."},
    )
    infonce_loss_weight: float = field(
        default=0.0,
        metadata={"help": "Weight of the user-side InfoNCE auxiliary loss."},
    )
    infonce_temperature: float = field(
        default=1.0,
        metadata={"help": "Temperature applied to normalized InfoNCE logits."},
    )
    infonce_projection_mode: Literal["separate", "shared"] = field(
        default="separate",
        metadata={
            "help": "InfoNCE query projection: `separate` uses recommendation_infonce_proj; `shared` reuses "
            "the active recommendation query projection also used by BPR/full-item CE."
        },
    )
    train_llm_lora: bool = field(
        default=False,
        metadata={
            "help": "Whether to unfreeze LLM LoRA parameters. This flag does not change the enabled loss terms."
        },
    )
    train_lightgcn_encoder: bool = field(
        default=True,
        metadata={"help": "Whether to update the LightGCN encoder during recommendation or graph-injection training."},
    )
    enable_lm_loss: bool = field(
        default=True,
        metadata={
            "help": "Whether to include the causal language-model cross-entropy loss during training. Labels remain "
            "available for recommendation query construction when disabled."
        },
    )
    eval_epoch_interval: int = field(
        default=1,
        metadata={"help": "When eval_strategy=epoch, run validation every N epochs."},
    )
    recommendation_projection_mode: Literal["single", "dual"] = field(
        default="dual",
        metadata={
            "help": "Recommendation projection: `single` projects only the LLM query into raw LightGCN space; "
            "`dual` uses separate query and item towers."
        },
    )
    evidence_ranking_study: bool = field(default=False)
    enable_evidence_util_loss: bool = field(default=False)
    evidence_util_loss_weight: float = field(default=0.005)
    evidence_util_margin: float = field(default=0.01)
    hard_negative_topk: int = field(default=100)
    hard_negative_count: int = field(default=7)
    recommendation_negative_sampling: Literal["fixed_num", "in_batch", "mixed_hard"] = field(
        default="fixed_num",
        metadata={"help": "BPR and InfoNCE negative source: fixed counts or the cross-rank optimizer window."},
    )
    in_batch_negative_filter: Literal["next_item_only", "all_positives"] = field(
        default="next_item_only",
        metadata={"help": "In-batch exclusion: current/pool next-item matches only, or all known training positives."},
    )
    in_batch_sampling_strategy: Literal["target_only", "history_global"] = field(
        default="target_only",
        metadata={"help": "target_only preserves legacy batch targets/users. history_global samples K=global "
                  "optimizer-window size items from current histories+targets and users from the full user table; "
                  "requires all_positives, with uniform sampling without replacement."},
    )
    bpr_num_negatives: int = field(
        default=1,
        metadata={"help": "Total number of random negative items sampled per query and epoch for BPR training."},
    )
    bpr_negative_chunk_size: int = field(
        default=0,
        metadata={
            "help": "Number of BPR negative items used by each virtual training record. Set to 0 to disable "
            "negative chunking and preserve the original single-step behavior."
        },
    )
    infonce_num_negatives: int = field(
        default=10,
        metadata={"help": "Number of random negative users sampled per query for InfoNCE training."},
    )
    gnn_injection_mode: Literal["anchor", "bridge", "direct", "zero"] = field(
        default="anchor",
        metadata={
            "help": "Graph embedding injection mode. `direct` uses the projected graph embedding without "
            "the anchor residual gate or fixed graph scale; `zero` preserves interleave placeholders but replaces "
            "their payloads with zero vectors for ablation."
        },
    )
    enable_gnn_injection: bool = field(
        default=True,
        metadata={"help": "Whether to inject graph embeddings into LLM token embeddings during train/eval."},
    )
    prompt_candidate_pool_size: int = field(
        default=0, metadata={"help": "Number of prompt candidate items (0 disables candidate-block processing)."},
    )
    enable_interleave_tokens: Optional[bool] = field(
        default=None,
        metadata={"help": "Whether Step1/Step2 interleave wrappers are inserted and their graph payloads injected."},
    )
    enable_item_token_injection: bool = field(
        default=True,
        metadata={"help": "Whether to inject Step-1 item graph embeddings at <|item_emb|> placeholders."},
    )
    enable_user_token_injection: bool = field(
        default=True,
        metadata={"help": "Whether to inject Step-2 neighboring-user graph embeddings at <|user_emb|> placeholders."},
    )
    zero_item_interleave_payload: bool = field(
        default=False,
        metadata={
            "help": "Whether to replace only Step-1 item payloads with exact zero vectors after collab_proj. "
            "The Step-3 learnable query payload is never affected."
        },
    )
    zero_user_interleave_payload: bool = field(
        default=False,
        metadata={
            "help": "Whether to replace only Step-2 neighboring-user payloads with exact zero vectors after "
            "collab_proj."
        },
    )
    gnn_injection_gate_init: float = field(
        default=-4.0,
        metadata={"help": "Initial scalar gate logit for anchor-residual graph embedding injection."},
    )
    graph_injection_scale: float = field(
        default=1.0,
        metadata={"help": "Fixed multiplier applied to the projected graph residual in anchor injection mode."},
    )
    semantic_item_embs_path: Optional[str] = field(
        default=None,
        metadata={
            "help": "Path to a precomputed item semantic embedding table used by <|semantic_emb|> injection."
        },
    )
    semantic_emb_dim: int = field(
        default=768,
        metadata={
            "help": "Input dimension of the semantic item embedding table when it cannot be inferred at model init."
        },
    )

    def __post_init__(self):
        if self.cf_backend not in (None, "lightgcn", "bert4rec", "sasrec"):
            raise ValueError("Unknown CF backend")
        if bool(self.cf_embeddings_path) != bool(self.cf_embeddings_sha256):
            raise ValueError("CF initialization requires a bundle path and pinned SHA256")
        if self.cf_embeddings_path and self.cf_backend not in ("bert4rec", "sasrec"):
            raise ValueError("CF embedding bundle requires a frozen CF backend")
        if self.sasrec_gate and (self.cf_backend not in (None, "sasrec") or self.sasrec_evidence_mode == "table"):
            raise ValueError("SASRec gate requires sequence evidence")
        if self.sasrec_evidence_mode is not None and self.cf_backend not in (None, "sasrec"):
            raise ValueError("SASRec Evidence mode requires the SASRec backend")
        if self.cf_backend in ("bert4rec", "sasrec") and self.enable_recommendation_train:
            if self.train_lightgcn_encoder or self.enable_infonce_loss or self.infonce_loss_weight != 0:
                raise ValueError("Frozen CF ablations require disabled CL and frozen CF tables")
        if (self.zero_item_interleave_payload or self.zero_user_interleave_payload
                or self.gnn_injection_mode == "zero"
                or self.recommendation_eval_payload_override == "zero"):
            raise ValueError("Payload-zero ablations are retired: disabled injection must remove its wrappers and tokens.")
        condition_switches = {"none": (False, False), "step1_only": (True, False), "step2_only": (False, True)}
        if self.recommendation_eval_evidence_intervention in condition_switches:
            item, user = condition_switches[self.recommendation_eval_evidence_intervention]
            self.enable_item_token_injection, self.enable_user_token_injection = item, user
            self.enable_interleave_tokens = self.enable_gnn_injection = item or user
        if self.evidence_contrastive_scope not in {"item_and_user", "item_only", "user_only"}:
            raise ValueError("Unknown evidence_contrastive_scope")
        if bool(self.generated_replay_trajectory_source) != bool(self.generated_replay_trajectory_source_sha256):
            raise ValueError("External trajectory source requires a pinned manifest SHA256")
        if self.generated_replay_trajectory_source and self.generated_replay_trajectory_mode != "stage1_once":
            raise ValueError("External trajectory import supports only stage1_once")
        injection_flags = (self.enable_gnn_injection, self.enable_item_token_injection,
                           self.enable_user_token_injection)
        if self.enable_interleave_tokens is None:
            self.enable_interleave_tokens = self.enable_gnn_injection and any(injection_flags[1:])
        if not self.enable_interleave_tokens or not self.enable_gnn_injection:
            self.enable_interleave_tokens = self.enable_gnn_injection = False
            self.enable_item_token_injection = self.enable_user_token_injection = False
            injection_flags = (False, False, False)
        if self.enable_recommendation_train and any(flag != self.enable_interleave_tokens for flag in injection_flags):
            raise ValueError("enable_interleave_tokens must match all three graph-injection switches")
        if self.contrastive_loss_mode not in {"original", "evidence_aware"}:
            raise ValueError("Unknown contrastive_loss_mode")
        if type(self.evidence_contrastive_interval) is not int or self.evidence_contrastive_interval < 1:
            raise ValueError("evidence_contrastive_interval must be a positive integer")
        if self.contrastive_loss_mode == "evidence_aware":
            if (not self.enable_infonce_loss or not self.enable_recommendation_train
                    or self.recommendation_train_query_source != "generated_replay"
                    or self.recommendation_negative_sampling != "fixed_num"
                    or self.generated_replay_query_hidden_cache or self.generated_replay_paired_ce
                    or self.gnn_injection_mode != "direct"):
                raise ValueError("Evidence-aware v1 requires fixed_num generated replay, direct injection, "
                                 "active CL, and no hidden cache/paired CE")
        if self.generated_replay_trajectory_mode not in {"online", "stage1_once", "checkpoint_once"}:
            raise ValueError("Unknown generated_replay_trajectory_mode")
        if self.generated_replay_prepare_only and self.generated_replay_trajectory_mode == "online":
            raise ValueError("Trajectory preparation requires a static trajectory mode")
        if bool(self.generated_replay_refresh_checkpoint) != (self.generated_replay_trajectory_mode == "checkpoint_once"):
            raise ValueError("Only checkpoint_once requires generated_replay_refresh_checkpoint")
        if self.generated_replay_trajectory_mode != "online":
            if (not self.generated_replay_trajectory_dir or not self.enable_recommendation_train
                    or self.recommendation_train_query_source != "generated_replay"
                    or self.generated_replay_query_hidden_cache
                    or self.generated_cot_replay_cache
                    or not (self.enable_bpr_loss or self.enable_full_item_ce_loss)
                    or self.recommendation_negative_sampling not in ("fixed_num", "mixed_hard")
                    or (self.enable_bpr_loss and self.bpr_negative_chunk_size <= 0)):
                raise ValueError("stage1_once requires a cache directory, fixed_num indexed generated replay, "
                                 "and no legacy/hidden cache")
        if self.gradient_monitor_steps < 0:
            raise ValueError("gradient_monitor_steps must be nonnegative.")
        def split_arg(arg):
            if isinstance(arg, str):
                return [item.strip() for item in arg.split(",")]
            return arg

        self.freeze_trainable_modules: List[str] = split_arg(self.freeze_trainable_modules)
        self.freeze_extra_modules: Optional[List[str]] = split_arg(self.freeze_extra_modules)
        self.lora_alpha: int = self.lora_alpha or self.lora_rank * 2
        self.lora_target: List[str] = split_arg(self.lora_target)
        self.additional_target: Optional[List[str]] = split_arg(self.additional_target)
        self.galore_target: List[str] = split_arg(self.galore_target)
        self.apollo_target: List[str] = split_arg(self.apollo_target)
        self.freeze_vision_tower = self.freeze_vision_tower or self.train_mm_proj_only
        self.freeze_multi_modal_projector = self.freeze_multi_modal_projector and not self.train_mm_proj_only
        self.use_ref_model = self.stage == "dpo" and self.pref_loss not in ["orpo", "simpo"]

        assert self.finetuning_type in ["lora", "freeze", "full"], "Invalid fine-tuning method."
        assert self.ref_model_quantization_bit in [None, 8, 4], "We only accept 4-bit or 8-bit quantization."
        assert self.reward_model_quantization_bit in [None, 8, 4], "We only accept 4-bit or 8-bit quantization."

        if self.stage == "ppo" and self.reward_model is None:
            raise ValueError("`reward_model` is necessary for PPO training.")

        if self.stage == "ppo" and self.reward_model_type == "lora" and self.finetuning_type != "lora":
            raise ValueError("`reward_model_type` cannot be lora for Freeze/Full PPO training.")

        if self.stage == "dpo" and self.pref_loss != "sigmoid" and self.dpo_label_smoothing > 1e-6:
            raise ValueError("`dpo_label_smoothing` is only valid for sigmoid loss function.")

        if self.use_llama_pro and self.finetuning_type == "full":
            raise ValueError("`use_llama_pro` is only valid for Freeze or LoRA training.")

        if self.finetuning_type == "lora" and (self.use_galore or self.use_apollo or self.use_badam):
            raise ValueError("Cannot use LoRA with GaLore, APOLLO or BAdam together.")

        if int(self.use_galore) + int(self.use_apollo) + (self.use_badam) > 1:
            raise ValueError("Cannot use GaLore, APOLLO or BAdam together.")

        if self.pissa_init and (self.stage in ["ppo", "kto"] or self.use_ref_model):
            raise ValueError("Cannot use PiSSA for current training stage.")

        if self.train_mm_proj_only and self.finetuning_type != "full":
            raise ValueError("`train_mm_proj_only` is only valid for full training.")

        if self.finetuning_type != "lora":
            if self.loraplus_lr_ratio is not None:
                raise ValueError("`loraplus_lr_ratio` is only valid for LoRA training.")

            if self.lora_learning_rate is not None or self.collab_proj_learning_rate is not None:
                raise ValueError("Module-specific LoRA/collab_proj learning rates require LoRA training.")

            if self.use_rslora:
                raise ValueError("`use_rslora` is only valid for LoRA training.")

            if self.use_dora:
                raise ValueError("`use_dora` is only valid for LoRA training.")

            if self.pissa_init:
                raise ValueError("`pissa_init` is only valid for LoRA training.")

        if self.lora_learning_rate is not None and self.lora_learning_rate <= 0:
            raise ValueError("`lora_learning_rate` must be greater than 0.")
        if self.collab_proj_learning_rate is not None and self.collab_proj_learning_rate <= 0:
            raise ValueError("`collab_proj_learning_rate` must be greater than 0.")
        if self.collab_proj_arch not in (None, "legacy", "ln_rms", "linear_ln", "linear_ln_rms_4tok", "linear_ln_rms_8tok", "linear_ln_rms_1tok_repeat4_gated"):
            raise ValueError("collab_proj_arch must be legacy, ln_rms, linear_ln, linear_ln_rms_4tok, linear_ln_rms_8tok, or linear_ln_rms_1tok_repeat4_gated.")
        if self.recommendation_eval_payload_override not in (None, "zero", "shuffle"):
            raise ValueError("recommendation_eval_payload_override must be zero or shuffle.")
        if self.recommendation_eval_payload_override and not (
            self.recommendation_eval_predictions_path or self.replay_query_token
        ):
            raise ValueError("Payload diagnostics require saved predictions outside dedicated Query eval.")
        if self.recommendation_eval_evidence_intervention not in {
            "correct", "none", "wrong_step1_item", "wrong_step2_user", "step1_only", "step2_only"
        }:
            raise ValueError("Unknown recommendation_eval_evidence_intervention.")
        if (self.recommendation_eval_payload_override is not None
                and self.recommendation_eval_evidence_intervention != "correct"):
            raise ValueError("Do not combine payload_override with evidence_intervention.")
        if (self.recommendation_eval_evidence_intervention != "correct"
                and not self.recommendation_eval_predictions_path):
            raise ValueError("Evidence counterfactual evaluation requires a saved shared generation.")
        if (self.recommendation_eval_evidence_intervention != "correct"
                and self.recommendation_eval_query_source != "generated"):
            raise ValueError("Evidence counterfactual evaluation requires generated queries.")
        if not 0 <= self.interleave_lora_freeze_ratio < 1:
            raise ValueError("interleave_lora_freeze_ratio must be in [0, 1).")
        if self.interleave_lora_freeze_ratio and (
            not self.train_llm_lora or self.enable_recommendation_train or not self.enable_lm_loss
        ):
            raise ValueError("Projection adaptation requires LoRA enabled, LM enabled and recommendation disabled.")
        if self.generated_replay_paired_ce:
            if not all(math.isfinite(value) for value in (
                self.generated_replay_paired_ce_beta, self.generated_replay_paired_ce_gamma,
                self.generated_replay_paired_ce_margin,
            )):
                raise ValueError("Paired CE coefficients must be finite.")
            if not (self.generated_replay_paired_ce_beta > self.generated_replay_paired_ce_gamma >= 0):
                raise ValueError("Paired CE requires beta > gamma >= 0.")
            if self.generated_replay_paired_ce_margin < 0:
                raise ValueError("Paired CE margin must be nonnegative.")
            if (self.recommendation_train_query_source != "generated_replay"
                or not self.enable_full_item_ce_loss or not self.enable_recommendation_train
                or not self.enable_gnn_injection or not self.train_llm_lora
                or self.gnn_injection_mode != "direct"
                or self.generated_cot_replay_cache or self.generated_replay_query_hidden_cache):
                raise ValueError("Paired CE requires uncached generated_replay, direct injection, LoRA and full-item CE.")
        if self.loraplus_lr_ratio is not None and self.lora_learning_rate is not None:
            raise ValueError("`lora_learning_rate` cannot be combined with `loraplus_lr_ratio`.")

        self.recommendation_eval_query_source = str(self.recommendation_eval_query_source).lower()
        if self.recommendation_eval_query_failure_policy not in ("zero", "exclude"):
            raise ValueError("recommendation_eval_query_failure_policy must be zero or exclude.")
        if self.recommendation_eval_query_source not in ["generated", "teacher_forced_label"]:
            raise ValueError("`recommendation_eval_query_source` must be one of `generated` or `teacher_forced_label`.")

        self.recommendation_train_query_source = str(self.recommendation_train_query_source).lower()
        if self.recommendation_train_query_source not in ["teacher_forced_label", "generated_replay"]:
            raise ValueError(
                "`recommendation_train_query_source` must be one of `teacher_forced_label` or `generated_replay`."
            )
        if self.generated_replay_lm_loss_interval <= 0:
            raise ValueError("`generated_replay_lm_loss_interval` must be greater than 0.")
        if self.generated_replay_decode_backend not in {"eager", "cuda_graph"}:
            raise ValueError("generated_replay_decode_backend must be eager or cuda_graph.")
        if self.generated_replay_batch_across_accumulation and (
            self.generated_replay_paired_ce or self.generated_replay_query_hidden_cache
            or self.recommendation_train_query_source != "generated_replay"
        ):
            raise ValueError("Window generation requires standard generated replay without paired CE or hidden caching.")
        if self.generated_replay_generation_batch_size is not None:
            if (
                self.per_device_generated_replay_batch_size != 1
                and self.per_device_generated_replay_batch_size != self.generated_replay_generation_batch_size
            ):
                raise ValueError(
                    "`per_device_generated_replay_batch_size` conflicts with the deprecated "
                    "`generated_replay_generation_batch_size`."
                )
            self.per_device_generated_replay_batch_size = self.generated_replay_generation_batch_size
        if self.per_device_generated_replay_batch_size <= 0:
            raise ValueError("`per_device_generated_replay_batch_size` must be greater than 0.")
        if self.generated_replay_query_retry_max_new_tokens <= 0:
            raise ValueError("`generated_replay_query_retry_max_new_tokens` must be greater than 0.")
        if self.generated_replay_debug_max_steps < -1:
            raise ValueError("`generated_replay_debug_max_steps` must be -1 or greater.")
        self.recommendation_query_anchor = str(self.recommendation_query_anchor).lower()
        if self.recommendation_query_anchor not in ["eos", "step3_item_name_end", "step3_item_emb"]:
            raise ValueError(
                "`recommendation_query_anchor` must be one of `eos`, `step3_item_name_end`, or `step3_item_emb`."
            )
        if self.train_step3_query_token and not (self.enable_step3_query_token or self.replay_query_token):
            raise ValueError("Training a Step 3 query token requires a query token mode.")
        if self.replay_query_token and (
            self.enable_step3_query_token or self.recommendation_query_anchor != "step3_item_name_end"
        ):
            raise ValueError("Dedicated replay query requires the original Step 3 opening-tag anchor.")

        self.recommendation_projection_mode = str(self.recommendation_projection_mode).lower()
        if self.recommendation_projection_mode not in ["single", "dual"]:
            raise ValueError("`recommendation_projection_mode` must be one of `single` or `dual`.")

        self.infonce_projection_mode = str(self.infonce_projection_mode).lower()
        if self.infonce_projection_mode not in ["separate", "shared"]:
            raise ValueError("`infonce_projection_mode` must be one of `separate` or `shared`.")

        self.gnn_injection_mode = str(self.gnn_injection_mode).lower()
        if self.gnn_injection_mode not in ["anchor", "bridge", "direct", "zero"]:
            raise ValueError("`gnn_injection_mode` must be one of `anchor`, `bridge`, `direct`, or `zero`.")

        if self.graph_injection_scale < 0:
            raise ValueError("`graph_injection_scale` must be non-negative.")

        if (
            self.lm_loss_weight < 0
            or self.bpr_loss_weight < 0
            or self.full_item_ce_loss_weight < 0
            or self.infonce_loss_weight < 0
            or self.segt_cos_loss_weight < 0
            or self.segt_recognition_loss_weight < 0
            or self.segt_category_loss_weight < 0
        ):
            raise ValueError("Loss weights must be non-negative.")

        if self.segt_infonce_temperature <= 0:
            raise ValueError("`segt_infonce_temperature` must be greater than 0.")
        if self.full_item_ce_temperature <= 0:
            raise ValueError("`full_item_ce_temperature` must be greater than 0.")
        if self.infonce_temperature <= 0:
            raise ValueError("`infonce_temperature` must be greater than 0.")
        if self.eval_epoch_interval <= 0:
            raise ValueError("`eval_epoch_interval` must be a positive integer.")

        active_losses = (self.enable_bpr_loss, self.enable_full_item_ce_loss, self.enable_infonce_loss)
        if self.enable_recommendation_train and not any(active_losses):
            raise ValueError("Recommendation training requires at least one enabled recommendation loss.")
        if any(active_losses) and not self.enable_recommendation_train:
            raise ValueError("Recommendation loss switches require `enable_recommendation_train=true`.")
        if self.enable_lm_loss and self.lm_loss_weight <= 0:
            raise ValueError("`lm_loss_weight` must be positive when LM loss is enabled.")
        if self.enable_bpr_loss and self.bpr_loss_weight <= 0:
            raise ValueError("`bpr_loss_weight` must be positive when BPR loss is enabled.")
        if self.enable_full_item_ce_loss and self.full_item_ce_loss_weight <= 0:
            raise ValueError("`full_item_ce_loss_weight` must be positive when full-item CE is enabled.")
        if self.enable_infonce_loss and self.infonce_loss_weight <= 0:
            raise ValueError("`infonce_loss_weight` must be positive when InfoNCE is enabled.")
        if self.enable_segt_train:
            if not self.semantic_item_embs_path:
                raise ValueError("SEGT training requires `semantic_item_embs_path`.")
            if not self.segt_llm_item_embs_path:
                raise ValueError("SEGT training requires `segt_llm_item_embs_path`.")
            if self.segt_recognition_loss_weight <= 0:
                raise ValueError("`segt_recognition_loss_weight` must be positive when SEGT training is enabled.")

        if self.recommendation_negative_sampling not in {"fixed_num", "in_batch", "mixed_hard"}:
            raise ValueError("`recommendation_negative_sampling` must be fixed_num, in_batch or mixed_hard.")
        if self.in_batch_negative_filter not in {"next_item_only", "all_positives"}:
            raise ValueError("`in_batch_negative_filter` must be next_item_only or all_positives.")
        if self.in_batch_sampling_strategy not in {"target_only", "history_global"}:
            raise ValueError("`in_batch_sampling_strategy` must be target_only or history_global.")
        if self.enable_evidence_util_loss or self.recommendation_negative_sampling == 'mixed_hard':
            if (self.recommendation_train_query_source != 'generated_replay'
                    or not self.generated_replay_batch_across_accumulation
                    or self.generated_replay_trajectory_mode != 'stage1_once'
                    or self.generated_replay_query_hidden_cache or self.train_lightgcn_encoder
                    or self.enable_infonce_loss or not self.enable_bpr_loss
                    or self.bpr_num_negatives != 15 or self.bpr_negative_chunk_size != 15):
                raise ValueError('Evidence ranking v1 requires frozen CF, static replay, CL off and 15 shared BPR negatives')
            if self.recommendation_negative_sampling not in ('fixed_num','mixed_hard'):
                raise ValueError('Evidence util supports fixed_num or mixed_hard only')
            if self.hard_negative_topk != 100 or self.hard_negative_count != 7:
                raise ValueError('Evidence ranking v1 fixes Top100 / hard7')
        if self.enable_evidence_util_loss:
            if (not self.enable_gnn_injection or not self.enable_user_token_injection
                    or not self.enable_interleave_tokens or self.gnn_injection_mode != 'direct'
                    or self.evidence_util_loss_weight <= 0 or self.evidence_util_margin < 0):
                raise ValueError('Util requires direct User injection and positive weight/nonnegative margin')
        if self.recommendation_negative_sampling == "in_batch":
            if self.in_batch_sampling_strategy == "history_global" and self.in_batch_negative_filter != "all_positives":
                raise ValueError("history_global requires in_batch_negative_filter=all_positives.")
            if (not self.enable_recommendation_train
                    or self.recommendation_train_query_source != "generated_replay"
                    or not self.generated_replay_batch_across_accumulation
                    or self.generated_replay_paired_ce
                    or self.generated_replay_query_hidden_cache):
                raise ValueError("in_batch requires recommendation training with generated_replay and "
                                 "generated_replay_batch_across_accumulation=true; paired_ce and "
                                 "query_hidden_cache are unsupported.")

        if self.recommendation_negative_sampling == "fixed_num" and self.bpr_num_negatives <= 0:
            raise ValueError("`bpr_num_negatives` must be greater than 0.")

        if self.recommendation_negative_sampling == "fixed_num" and self.bpr_negative_chunk_size < 0:
            raise ValueError("`bpr_negative_chunk_size` must be non-negative.")

        if self.recommendation_negative_sampling == "fixed_num" and self.enable_bpr_loss and self.bpr_negative_chunk_size > 0:
            if self.bpr_negative_chunk_size > self.bpr_num_negatives:
                raise ValueError(
                    "`bpr_negative_chunk_size` cannot exceed `bpr_num_negatives`."
                )
            if self.bpr_num_negatives % self.bpr_negative_chunk_size != 0:
                raise ValueError(
                    "`bpr_num_negatives` must be divisible by `bpr_negative_chunk_size`."
                )

        if self.recommendation_negative_sampling == "fixed_num" and self.infonce_num_negatives <= 0:
            raise ValueError("`infonce_num_negatives` must be greater than 0.")

    def to_dict(self) -> Dict[str, Any]:
        args = asdict(self)
        args = {k: f"<{k.upper()}>" if k.endswith("api_key") else v for k, v in args.items()}
        return args
