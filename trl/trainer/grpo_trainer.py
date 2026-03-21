# Copyright 2020-2025 The HuggingFace Team. All rights reserved.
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
import copy
import inspect
import os
import socket
import subprocess
import sys
import time
import textwrap
import warnings
from collections import defaultdict, deque
from contextlib import nullcontext
from functools import partial
from pathlib import Path
from typing import Any, Callable, Optional, Union
from PIL import Image
import datasets
import torch
import torch.utils.data
import transformers
from accelerate import logging
from accelerate.utils import broadcast_object_list, gather, gather_object, is_peft_model, set_seed
from datasets import Dataset, IterableDataset
from torch import nn
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.utils.data import DataLoader, Sampler
from .reward_infer import reward_infer
from transformers import (
    AutoConfig,
    AutoModelForSequenceClassification,
    AutoProcessor,
    AutoTokenizer,
    GenerationConfig,
    PreTrainedModel,
    PreTrainedTokenizerBase,
    ProcessorMixin,
    TrainerCallback,
    is_wandb_available,
)
try:
    from transformers import is_trackio_available
except ImportError:  # older transformers versions without TrackIO integration
    def is_trackio_available() -> bool:
        return False
from transformers.trainer_utils import seed_worker
from transformers.utils import is_datasets_available, is_peft_available, is_rich_available
from .reward_prompt import build_judge_prompt
from ..data_utils import (
    apply_chat_template,
    is_conversational,
    prepare_multimodal_messages,
    prepare_multimodal_messages_vllm,
)
from ..extras.profiling import profiling_context, profiling_decorator
from ..extras.vllm_client import VLLMClient
from ..import_utils import is_liger_kernel_available, is_vllm_available
from ..models import prepare_deepspeed, prepare_fsdp, prepare_peft_model, unwrap_model_for_generation
from ..models.utils import _ForwardRedirection
from .base_trainer import BaseTrainer
from .callbacks import SyncRefModelCallback
from .grpo_config import GRPOConfig
from .utils import (
    RepeatSampler,
    disable_dropout_in_model,
    ensure_master_addr_port,
    entropy_from_logits,
    get_config_model_id,
    identity,
    nanmax,
    nanmin,
    nanstd,
    pad,
    print_prompt_completions_sample,
    selective_log_softmax,
    shuffle_sequence_dict,
    split_pixel_values_by_grid,
    split_tensor_dict,
    unsplit_pixel_values_by_grid,
)
from .parallel_generate_vlm import parallel_iterative_mm_generate


if is_peft_available():
    from peft import PeftConfig, PeftModel

if is_liger_kernel_available():
    from liger_kernel.chunked_loss import LigerFusedLinearGRPOLoss

if is_vllm_available():
    from vllm import LLM, SamplingParams
    from vllm.sampling_params import GuidedDecodingParams

if is_wandb_available():
    import wandb

if is_trackio_available():
    import trackio


def truncate_long_strings(data, max_length=150):
    """
    递归遍历字典或列表，将超过 max_length 的超长字符串（如 Base64 编码）截断。
    避免多模态数据在 print 或 logging 时打爆控制台。
    """
    if isinstance(data, dict):
        return {k: truncate_long_strings(v, max_length) for k, v in data.items()}
    elif isinstance(data, list):
        return [truncate_long_strings(item, max_length) for item in data]
    elif isinstance(data, tuple):
        return tuple(truncate_long_strings(item, max_length) for item in data)
    elif isinstance(data, str):
        if len(data) > max_length:
            return data[:max_length] + f"... [Truncated, total_len={len(data)}]"
        return data
    else:
        # 兼容处理 PIL Image 等其他不属于以上类型的对象，直接返回
        return data


logger = logging.get_logger(__name__)


def _infer_public_vllm_host(args: GRPOConfig) -> str:
    if getattr(args, "vllm_server_public_host", None):
        return args.vllm_server_public_host  # type: ignore[return-value]
    # For multi-node training, MASTER_ADDR is typically a routable hostname/IP.
    master_addr = os.environ.get("MASTER_ADDR")
    if master_addr:
        return master_addr
    try:
        return socket.gethostbyname(socket.gethostname())
    except Exception:
        return "127.0.0.1"


def _broadcast_one(obj):
    # Use torch.distributed if available, otherwise fall back to accelerate helper.
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        container = [obj]
        torch.distributed.broadcast_object_list(container, src=0)
        return container[0]
    container = [obj]
    broadcast_object_list(container)
    return container[0]


def _auto_start_vllm_server_if_needed(
    *,
    training_args: GRPOConfig,
    model_id: str,
    timeout_s: float,
) -> tuple[str, Optional[subprocess.Popen]]:
    """
    Auto-start TRL vLLM server on rank0 and broadcast base_url to all ranks.

    Returns:
        (base_url, popen) where popen is only non-None on rank0 when auto-started.
    """
    if not (training_args.use_vllm and training_args.vllm_mode == "server" and training_args.vllm_server_auto_start):
        base_url = (
            training_args.vllm_server_base_url
            if training_args.vllm_server_base_url is not None
            else f"http://{training_args.vllm_server_host}:{training_args.vllm_server_port}"
        )
        base_url = _broadcast_one(base_url)
        return base_url, None

    if training_args.vllm_server_base_url is not None:
        base_url = training_args.vllm_server_base_url
    else:
        public_host = _infer_public_vllm_host(training_args)
        base_url = f"http://{public_host}:{training_args.vllm_server_port}"
    popen: Optional[subprocess.Popen] = None

    if torch.distributed.is_available() and torch.distributed.is_initialized():
        is_rank0 = torch.distributed.get_rank() == 0
    else:
        # In practice accelerate will have initialized distributed already, but keep it safe.
        is_rank0 = True

    if is_rank0:
        # If base_url was provided, use its port for the server process too.
        port = training_args.vllm_server_port
        try:
            from urllib.parse import urlparse

            parsed = urlparse(base_url)
            if parsed.port is not None:
                port = parsed.port
        except Exception:
            pass

        cmd = [
            sys.executable,
            "-m",
            "trl.scripts.vllm_serve",
            "--model",
            model_id,
            "--host",
            "0.0.0.0",
            "--port",
            str(port),
            "--tensor_parallel_size",
            str(training_args.vllm_server_tensor_parallel_size),
            "--data_parallel_size",
            str(training_args.vllm_server_data_parallel_size),
            "--gpu_memory_utilization",
            str(training_args.vllm_server_gpu_memory_utilization),
        ]
        if training_args.vllm_server_max_model_len is not None:
            cmd += ["--max_model_len", str(training_args.vllm_server_max_model_len)]
        if getattr(training_args, "vllm_server_enforce_eager", False):
            cmd += ["--enforce_eager"]
        if getattr(training_args, "vllm_server_trust_remote_code", False):
            cmd += ["--trust_remote_code"]

        env = os.environ.copy()
        env["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
        if training_args.vllm_server_launch_cuda_visible_devices:
            env["CUDA_VISIBLE_DEVICES"] = training_args.vllm_server_launch_cuda_visible_devices

        popen = subprocess.Popen(cmd, env=env)

        # Block until server is up (or timeout). We don't store the client, just use it as a health-check.
        VLLMClient(base_url=base_url, connection_timeout=timeout_s)

    base_url = _broadcast_one(base_url)
    return base_url, popen


def _debug_rank_device_prefix() -> str:
    try:
        host = socket.gethostname()
    except Exception:
        host = "unknown-host"
    pid = os.getpid()
    # Accelerate rank info is sometimes unavailable early; use env as fallback.
    rank = os.environ.get("RANK", "?")
    local_rank = os.environ.get("LOCAL_RANK", "?")
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "<unset>")
    if torch.cuda.is_available():
        try:
            cur = torch.cuda.current_device()
            name = torch.cuda.get_device_name(cur)
        except Exception:
            cur = "?"
            name = "?"
        cuda = f"cuda:{cur}({name})"
    else:
        cuda = "cpu"
    return f"[debug][{host} pid={pid} rank={rank} local_rank={local_rank} visible={visible} device={cuda}]"

# What we call a reward function is a callable that takes a list of prompts and completions and returns a list of
# rewards. When it's a string, it's a model ID, so it's loaded as a pretrained model.
RewardFunc = Union[str, PreTrainedModel, Callable[[list, list], list[float]]]

# What we call a rollout function is a callable that takes prompts (list), args (GRPOConfig), and processing_class as
# parameters and returns a dict of generation results. Those results must include "prompt_ids", "completion_ids", and
# "logprobs" fields. Any extra fields (per-completion) are forwarded to the reward functions.
RolloutFunc = Callable[[list[str], Any, Any], dict[str, Any]]


class GRPOTrainer(BaseTrainer):
    """
    Trainer for the Group Relative Policy Optimization (GRPO) method. This algorithm was initially proposed in the
    paper [DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language
    Models](https://huggingface.co/papers/2402.03300).

    Example:

    ```python
    from datasets import load_dataset
    from trl import GRPOTrainer

    dataset = load_dataset("trl-lib/tldr", split="train")


    def reward_func(completions, **kwargs):
        # Dummy reward function that rewards completions with more unique letters.
        return [float(len(set(completion))) for completion in completions]


    trainer = GRPOTrainer(
        model="Qwen/Qwen2-0.5B-Instruct",
        reward_funcs=reward_func,
        train_dataset=dataset,
    )

    trainer.train()
    ```

    Args:
        model (`Union[str, PreTrainedModel]`):
            Model to be trained. Can be either:

            - A string, being the *model id* of a pretrained model hosted inside a model repo on huggingface.co, or a
              path to a *directory* containing model weights saved using
              [`~transformers.PreTrainedModel.save_pretrained`], e.g., `'./my_model_directory/'`. The model is loaded
              using [`~transformers.AutoModelForCausalLM.from_pretrained`] with the keyword arguments in
              `args.model_init_kwargs`.
            - A [`~transformers.PreTrainedModel`] object. Only causal language models are supported.
        reward_funcs (`Union[RewardFunc, list[RewardFunc]]`):
            Reward functions to be used for computing the rewards. To compute the rewards, we call all the reward
            functions with the prompts and completions and sum the rewards. Can be either:

            - A single reward function, such as:
                - A string: The *model ID* of a pretrained model hosted inside a model repo on huggingface.co, or a
                path to a *directory* containing model weights saved using
                [`~transformers.PreTrainedModel.save_pretrained`], e.g., `'./my_model_directory/'`. The model is loaded
                using [`~transformers.AutoModelForSequenceClassification.from_pretrained`] with `num_labels=1` and the
                keyword arguments in `args.model_init_kwargs`.
                - A [`~transformers.PreTrainedModel`] object: Only sequence classification models are supported.
                - A custom reward function: The function is provided with the prompts and the generated completions,
                  plus any additional columns in the dataset. It should return a list of rewards. Custom reward
                  functions can also return `None` when the reward is not applicable to those samples. This is useful
                  for multi-task training where different reward functions apply to different types of samples. When a
                  reward function returns `None` for a sample, that reward function is excluded from the reward
                  calculation for that sample. For more details, see [Using a custom reward
                  function](#using-a-custom-reward-function).

                  The trainer's state is also passed to the reward function. The trainer's state is an instance of
                  [`~transformers.TrainerState`] and can be accessed by accessing the `trainer_state` argument to the
                  reward function's signature.
            - A list of reward functions, where each item can independently be any of the above types. Mixing different
            types within the list (e.g., a string model ID and a custom reward function) is allowed.
        args ([`GRPOConfig`], *optional*):
            Configuration for this trainer. If `None`, a default configuration is used.
        train_dataset ([`~datasets.Dataset`] or [`~datasets.IterableDataset`]):
            Dataset to use for training. It must include a column `"prompt"`. Any additional columns in the dataset is
            ignored. The format of the samples can be either:

            - [Standard](dataset_formats#standard): Each sample contains plain text.
            - [Conversational](dataset_formats#conversational): Each sample contains structured messages (e.g., role
              and content).
        eval_dataset ([`~datasets.Dataset`], [`~datasets.IterableDataset`] or `dict[str, Union[Dataset, IterableDataset]]`):
            Dataset to use for evaluation. It must meet the same requirements as `train_dataset`.
        processing_class ([`~transformers.PreTrainedTokenizerBase`], [`~transformers.ProcessorMixin`], *optional*):
            Processing class used to process the data. The padding side must be set to "left". If `None`, the
            processing class is loaded from the model's name with [`~transformers.AutoProcessor.from_pretrained`]. A
            padding token, `tokenizer.pad_token`, must be set. If the processing class has not set a padding token,
            `tokenizer.eos_token` will be used as the default.
        reward_processing_classes ([`~transformers.PreTrainedTokenizerBase`] or `list[PreTrainedTokenizerBase]`, *optional*):
            Processing classes corresponding to the reward functions specified in `reward_funcs`. Can be either:

            - A single processing class: Used when `reward_funcs` contains only one reward function.
            - A list of processing classes: Must match the order and length of the reward functions in `reward_funcs`.
            If set to `None`, or if an element of the list corresponding to a [`~transformers.PreTrainedModel`] is
            `None`, the tokenizer for the model is automatically loaded using
            [`~transformers.AutoTokenizer.from_pretrained`]. For elements in `reward_funcs` that are custom reward
            functions (not [`~transformers.PreTrainedModel`]), the corresponding entries in `reward_processing_classes`
            are ignored.
        callbacks (list of [`~transformers.TrainerCallback`], *optional*):
            List of callbacks to customize the training loop. Will add those to the list of default callbacks detailed
            in [here](https://huggingface.co/docs/transformers/main_classes/callback).

            If you want to remove one of the default callbacks used, use the [`~transformers.Trainer.remove_callback`]
            method.
        optimizers (`tuple[torch.optim.Optimizer, torch.optim.lr_scheduler.LambdaLR]`, *optional*, defaults to `(None, None)`):
            A tuple containing the optimizer and the scheduler to use. Will default to an instance of [`AdamW`] on your
            model and a scheduler given by [`get_linear_schedule_with_warmup`] controlled by `args`.
        peft_config ([`~peft.PeftConfig`], *optional*):
            PEFT configuration used to wrap the model. If `None`, the model is not wrapped.
        rollout_func (`RolloutFunc`, *optional*):
            Function to use for generating completions. It must take prompts, args, and processing_class as parameters
            and return a dict with `"prompt_ids"`, `"completion_ids"`, and `"logprobs"` fields. Any other fields that
            are forwarded to the reward functions. This feature is experimental and may change or be removed at any
            time without prior notice.
    """

    _tag_names = ["trl", "grpo"]
    _name = "GRPO"
    _paper = {
        "title": "DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models",
        "id": "2402.03300",
        # docstyle-ignore
        "citation": textwrap.dedent("""\
            @article{shao2024deepseekmath,
                title        = {{DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models}},
                author       = {Zhihong Shao and Peiyi Wang and Qihao Zhu and Runxin Xu and Junxiao Song and Mingchuan Zhang and Y. K. Li and Y. Wu and Daya Guo},
                year         = 2024,
                eprint       = {arXiv:2402.03300},
            }
            """),
    }

    def __init__(
        self,
        model: Union[str, PreTrainedModel],
        reward_funcs: Union[RewardFunc, list[RewardFunc]],
        args: Optional[GRPOConfig] = None,
        train_dataset: Optional[Union[Dataset, IterableDataset]] = None,
        eval_dataset: Optional[Union[Dataset, IterableDataset, dict[str, Union[Dataset, IterableDataset]]]] = None,
        processing_class: Optional[Union[PreTrainedTokenizerBase, ProcessorMixin]] = None,
        reward_processing_classes: Optional[Union[PreTrainedTokenizerBase, list[PreTrainedTokenizerBase]]] = None,
        callbacks: Optional[list[TrainerCallback]] = None,
        optimizers: tuple[Optional[torch.optim.Optimizer], Optional[torch.optim.lr_scheduler.LambdaLR]] = (None, None),
        peft_config: Optional["PeftConfig"] = None,
        rollout_func: Optional[RolloutFunc] = None,
    ):
        # Args
        if args is None:
            model_name = model if isinstance(model, str) else get_config_model_id(model.config)
            model_name = model_name.split("/")[-1]
            args = GRPOConfig(f"{model_name}-GRPO")

        # Models
        # Trained model
        model_init_kwargs = args.model_init_kwargs or {}
        if isinstance(model, str):
            model_id = model
            dtype = model_init_kwargs.get("dtype")
            if isinstance(dtype, torch.dtype) or dtype == "auto" or dtype is None:
                pass  # dtype is already a torch.dtype or "auto" or None
            elif isinstance(dtype, str):  # it's a str, but not "auto"
                dtype = getattr(torch, dtype)
                model_init_kwargs["dtype"] = dtype
            else:
                raise ValueError(
                    "Invalid `dtype` passed to `GRPOConfig`. Expected either 'auto' or a string representing "
                    f"a `torch.dtype` (e.g., 'float32'), but got {dtype}."
                )

            # Some architectures (e.g. certain Qwen VL versions) do not accept a `dtype` kwarg
            # in their `__init__`, but do support `torch_dtype` in `from_pretrained`.
            # For maximum compatibility with older transformers, map `dtype` -> `torch_dtype`.
            if "dtype" in model_init_kwargs and "torch_dtype" not in model_init_kwargs:
                model_init_kwargs["torch_dtype"] = model_init_kwargs.pop("dtype")
            # Disable caching if gradient checkpointing is enabled (not supported)
            config = AutoConfig.from_pretrained(model_id)
            architecture = getattr(transformers, config.architectures[0])
            model = architecture.from_pretrained(model_id, **model_init_kwargs)
        else:
            model_id = get_config_model_id(model.config)
            if args.model_init_kwargs is not None:
                logger.warning(
                    "You passed `model_init_kwargs` to the `GRPOConfig`, but your model is already instantiated. "
                    "The `model_init_kwargs` will be ignored."
                )

        # Some models (SmolVLM/Idefics3) don't support `logits_to_keep` argument and error out if we pass it
        # Inspect the forward method before we wrap the model with PEFT
        self.model_kwarg_keys = (
            inspect.signature(model.forward).parameters.keys()
            if not hasattr(model, "get_base_model")
            else inspect.signature(model.get_base_model().forward).parameters.keys()
        )

        if peft_config is not None or (is_peft_available() and isinstance(model, PeftModel)):
            model = prepare_peft_model(model, peft_config, args)

        # Processing class
        if processing_class is None:
            processing_class = AutoProcessor.from_pretrained(get_config_model_id(model.config), truncation_side="left")

        # Handle pad token for processors or tokenizers
        if isinstance(processing_class, ProcessorMixin):
            tokenizer = processing_class.tokenizer
        elif isinstance(processing_class, PreTrainedTokenizerBase):
            tokenizer = processing_class
        else:
            raise TypeError("The `processing_class` must be either a `PreTrainedTokenizerBase` or a `ProcessorMixin`")

        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        self.pad_token = tokenizer.pad_token
        self.pad_token_id = tokenizer.pad_token_id
        self.eos_token_id = tokenizer.eos_token_id

        # ---------------- Reward VLM（每个 rank 常驻自己的 GPU） ----------------
        # 可选：在 GRPOConfig 中添加 `reward_model_name_or_path` 字段；若未提供则不启用 VLM reward。
        # 重要：这里在 super().__init__() / DeepSpeed 初始化之前仅保存路径和 processor，
        # 实际模型加载推迟到 super().__init__() 之后（见下方 _init_reward_model），
        # 确保 4bit RM 不被 DeepSpeed ZeRO.Init() 上下文管理器包裹。
        self.reward_model = None
        self.reward_processor = None
        self.reward_model_name_or_path = getattr(args, "reward_model_name_or_path", None)
        self.reward_model_lazy_load = False
        if self.reward_model_name_or_path is not None:
            self.reward_processor = AutoProcessor.from_pretrained(self.reward_model_name_or_path)

        # Reward functions
        if not isinstance(reward_funcs, list):
            reward_funcs = [reward_funcs]
        self.reward_func_names = []
        for i, reward_func in enumerate(reward_funcs):
            if isinstance(reward_func, str):
                reward_funcs[i] = AutoModelForSequenceClassification.from_pretrained(
                    reward_func, num_labels=1, **model_init_kwargs
                )
            if isinstance(reward_funcs[i], nn.Module):  # Use Module over PretrainedModel for compat w/ compiled models
                self.reward_func_names.append(get_config_model_id(reward_funcs[i].config).split("/")[-1])
            else:
                self.reward_func_names.append(reward_funcs[i].__name__)
        self.reward_funcs = reward_funcs

        # Reward weights
        if args.reward_weights is not None:
            if len(args.reward_weights) != len(reward_funcs):
                raise ValueError(
                    f"Number of reward weights ({len(args.reward_weights)}) must match number of reward "
                    f"functions ({len(reward_funcs)})"
                )
            self.reward_weights = torch.tensor(args.reward_weights, dtype=torch.float32)
        else:
            self.reward_weights = torch.ones(len(reward_funcs), dtype=torch.float32)

        # Reward processing class
        if reward_processing_classes is None:
            reward_processing_classes = [None] * len(reward_funcs)
        elif not isinstance(reward_processing_classes, list):
            reward_processing_classes = [reward_processing_classes]
        if len(reward_processing_classes) != len(reward_funcs):
            raise ValueError(
                f"The number of reward processing classes ({len(reward_processing_classes)}) must match the number of "
                f"reward functions ({len(reward_funcs)})."
            )

        for i, (reward_processing_class, reward_func) in enumerate(zip(reward_processing_classes, reward_funcs)):
            if isinstance(reward_func, PreTrainedModel):
                if reward_processing_class is None:
                    reward_processing_class = AutoTokenizer.from_pretrained(get_config_model_id(reward_func.config))
                if reward_processing_class.pad_token_id is None:
                    reward_processing_class.pad_token = reward_processing_class.eos_token
                # The reward model computes the reward for the latest non-padded token in the input sequence.
                # So it's important to set the pad token ID to the padding token ID of the processing class.
                reward_func.config.pad_token_id = reward_processing_class.pad_token_id
                reward_processing_classes[i] = reward_processing_class

        self.reward_processing_classes = reward_processing_classes

        # Rollout function
        if rollout_func is not None and os.environ.get("TRL_EXPERIMENTAL_SILENCE", "0") != "1":
            warnings.warn(
                "You are importing from 'rollout_func', which is an experimental feature. This API may change or be "
                "removed at any time without prior notice. Silence this warning by setting environment variable "
                "TRL_EXPERIMENTAL_SILENCE=1.",
                UserWarning,
                stacklevel=2,
            )
        self.rollout_func = rollout_func

        # Training arguments
        self.max_prompt_length = args.max_prompt_length
        self.max_completion_length = args.max_completion_length  # = |o_i| in the GRPO paper
        self.num_generations = args.num_generations  # = G in the GRPO paper
        self.chat_template_kwargs = args.chat_template_kwargs or {}
        self.temperature = args.temperature
        self.top_p = args.top_p
        self.top_k = args.top_k
        self.min_p = args.min_p
        self.repetition_penalty = args.repetition_penalty
        self.use_transformers_paged = args.use_transformers_paged
        self.use_vllm = args.use_vllm
        self.vllm_mode = args.vllm_mode
        self.vllm_gpu_memory_utilization = args.vllm_gpu_memory_utilization  # only applies to colocation mode
        self.vllm_tensor_parallel_size = args.vllm_tensor_parallel_size  # only applies to colocation mode
        self.vllm_importance_sampling_correction = args.vllm_importance_sampling_correction
        self.vllm_importance_sampling_cap = args.vllm_importance_sampling_cap
        self.use_liger_loss = args.use_liger_loss
        self.loss_type = args.loss_type
        self.scale_rewards = args.scale_rewards
        self.importance_sampling_level = args.importance_sampling_level
        self.mask_truncated_completions = args.mask_truncated_completions
        self.top_entropy_quantile = args.top_entropy_quantile
        if self.use_liger_loss and self.top_entropy_quantile < 1.0:
            raise NotImplementedError(
                "Liger Kernels don't currently support masking token positions based on entropy."
            )
        if self.use_liger_loss and not self.importance_sampling_level == "token":
            raise NotImplementedError(
                "Liger Kernels currently only support token-level importance sampling. Please set"
                "`importance_sampling_level` to 'token'."
            )

        # Datasets
        self.shuffle_dataset = args.shuffle_dataset

        if (
            isinstance(train_dataset, IterableDataset)
            or isinstance(eval_dataset, IterableDataset)
            or (
                isinstance(eval_dataset, dict) and any(isinstance(ds, IterableDataset) for ds in eval_dataset.values())
            )
        ):
            # See https://github.com/huggingface/trl/issues/3213
            raise NotImplementedError(
                "Iterable datasets are not yet supported in GRPOTrainer. Please use a standard dataset instead."
            )

        # Multi-step
        self.num_iterations = args.num_iterations  # = 𝜇 in the GRPO paper
        self.epsilon_low = args.epsilon
        self.epsilon_high = args.epsilon_high if args.epsilon_high is not None else args.epsilon
        # Tracks the number of iterations (forward + backward passes), including those within a grad accum cycle
        self._step = 0
        # Buffer the batch to reuse generated outputs across multiple updates. For more details, see
        # `_get_train_sampler` and `_prepare_inputs`.
        self._buffered_inputs = None

        # The trainer estimates the number of FLOPs (floating-point operations) using the number of elements in the
        # input tensor associated with the key "input_ids". However, in GRPO, the sampled data does not include the
        # "input_ids" key. Instead, the available keys is "prompt". As a result, the trainer issues the warning:
        # "Could not estimate the number of tokens of the input, floating-point operations will not be computed." To
        # suppress this warning, we set the "estimate_tokens" key in the model's "warnings_issued" dictionary to True.
        # This acts as a flag to indicate that the warning has already been issued.
        # Some PEFT-wrapped models / some transformer versions might not expose `warnings_issued`.
        # Create it on-demand to avoid crashing during trainer init.
        if not hasattr(model, "warnings_issued") or getattr(model, "warnings_issued") is None:
            setattr(model, "warnings_issued", {})
        model.warnings_issued["estimate_tokens"] = True

        super().__init__(
            model=model,
            args=args,
            data_collator=identity,  # No data collation is needed in GRPO
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            processing_class=processing_class,
            callbacks=callbacks,
            optimizers=optimizers,
            # In Trainer, `training_step` scales the loss by `gradient_accumulation_steps` only if `compute_loss_func`
            # is None. For DAPO, loss scaling instead depends on the total number of completions tokens across the
            # global accumulated batch. To control scaling ourselves, we must disable Trainer’s built-in scaling. The
            # simplest (though a bit hacky) way is to set `compute_loss_func` to any non-None value, which bypasses
            # that behavior without rewriting `training_step`.
            compute_loss_func="non-None value to disable scaling",
        )

        # Reference model
        self.beta = args.beta
        if self.beta == 0.0:
            # If beta is 0.0, the reference model is not needed
            self.ref_model = None
        elif is_peft_model(model):
            # If PEFT is used, the reference model is not needed since the adapter can be disabled
            # to revert to the initial model.
            self.ref_model = None
        else:
            # For deepspeed, fsdp or non-distributed models, create a reference model from scratch
            config = AutoConfig.from_pretrained(model_id)
            architecture = getattr(transformers, config.architectures[0])
            self.ref_model = architecture.from_pretrained(model_id, **model_init_kwargs)

        # Disable dropout in the models
        if args.disable_dropout:
            disable_dropout_in_model(model)
            if self.ref_model is not None:
                disable_dropout_in_model(self.ref_model)

        # Liger loss
        if self.use_liger_loss:
            if not is_liger_kernel_available():
                raise ImportError(
                    "Liger is required to use `liger_loss` as the GRPO loss. Run `pip install liger-kernel`."
                )
            # redirect the model.module forward to the model forward to ensure pre-forward hooks are called
            self._forward_redirection = _ForwardRedirection()

            self.liger_grpo_loss = LigerFusedLinearGRPOLoss(
                beta=self.beta,
                epsilon_low=self.epsilon_low,
                epsilon_high=self.epsilon_high,
                temperature=self.temperature,
                use_ref_model=self.beta != 0.0,
                loss_type=self.loss_type,
                max_completion_length=self.max_completion_length,
            )

        # Initialize the metrics
        self._metrics = {"train": defaultdict(list), "eval": defaultdict(list)}
        self._total_train_tokens = 0
        self.log_completions = args.log_completions
        self.wandb_log_unique_prompts = args.wandb_log_unique_prompts
        self.num_completions_to_print = args.num_completions_to_print
        # Keep logs sized to the generation batch to record only outputs from the latest model update.
        self._logs = {
            "images": deque(maxlen=args.generation_batch_size),
            "prompt": deque(maxlen=args.generation_batch_size),
            "completion": deque(maxlen=args.generation_batch_size),
            "rewards": defaultdict(lambda: deque(maxlen=args.generation_batch_size)),
            "advantages": deque(maxlen=args.generation_batch_size),
        }

        # Ensure each process receives a unique seed to prevent duplicate completions when generating with
        # transformers if num_generations exceeds per_device_train_batch_size. We could skip it if we use vLLM, but
        # it's safer to set it in all cases.
        # set_seed(args.seed, device_specific=True)

        if self.use_vllm:
            if not is_vllm_available():
                raise ImportError(
                    "vLLM is not available and `use_vllm` is set to True. Please install vLLM with "
                    "`pip install trl[vllm]` to use it."
                )

            if self.vllm_mode == "server":
                base_url, popen = _auto_start_vllm_server_if_needed(
                    training_args=args,
                    model_id=getattr(model, "name_or_path", None) or getattr(model, "name_or_path", "unknown-model"),
                    timeout_s=args.vllm_server_timeout,
                )
                self._vllm_server_popen = popen
                if popen is not None:
                    # Best-effort cleanup. Server should be managed externally for long runs if preferred.
                    import atexit

                    atexit.register(lambda: popen.terminate())

                if self.accelerator.is_main_process:
                    self.vllm_client = VLLMClient(
                        base_url=base_url,
                        group_port=args.vllm_weight_update_group_port,
                        connection_timeout=args.vllm_server_timeout,
                    )
                    self.vllm_client.init_communicator(device=torch.cuda.current_device())

            elif self.vllm_mode == "colocate":
                # Make sure vllm_tensor_parallel_size group size evenly divides the world size - each group should have
                # the same number of ranks
                if not self.accelerator.num_processes % self.vllm_tensor_parallel_size == 0:
                    raise ValueError(
                        f"vllm_tensor_parallel_size ({self.vllm_tensor_parallel_size}) must divide world size "
                        f"({self.accelerator.num_processes}) evenly."
                    )

                if self.vllm_tensor_parallel_size > 1:
                    # Create subgroups of ranks for TP, each group with `vllm_tensor_parallel_size` ranks.
                    # For example, if world_size=8 and vllm_tensor_parallel_size=2 → groups: [0,1], [2,3], [4,5], [6,7]
                    self.tp_group, _ = torch.distributed.new_subgroups_by_enumeration(
                        [
                            list(range(i * self.vllm_tensor_parallel_size, (i + 1) * self.vllm_tensor_parallel_size))
                            for i in range(self.accelerator.num_processes // self.vllm_tensor_parallel_size)
                        ]
                    )

                # vLLM requires the environment variables to be set for distributed training.
                os.environ["RANK"] = str(self.accelerator.process_index)
                os.environ["LOCAL_RANK"] = str(self.accelerator.local_process_index)
                os.environ["WORLD_SIZE"] = str(self.accelerator.num_processes)
                # Ensure distributed rendezvous variables are set without colliding across concurrent runs
                ensure_master_addr_port()

                if self.max_prompt_length is not None and self.max_completion_length is not None:
                    max_model_len = self.max_prompt_length + self.max_completion_length
                else:
                    max_model_len = None
                # Build LLM kwargs compatible with both vLLM 0.9.x and 0.10.x.
                # Params like logprobs_mode were added in 0.10 and don't exist in 0.9.
                # We probe EngineArgs (which receives **kwargs from LLM) to decide.
                try:
                    from vllm.engine.arg_utils import EngineArgs as _EngineArgs
                    import inspect as _inspect
                    _engine_params = set(_inspect.signature(_EngineArgs.__init__).parameters.keys())
                except Exception:
                    _engine_params = set()

                _llm_kwargs = dict(
                    model=model.name_or_path,
                    tensor_parallel_size=args.vllm_tensor_parallel_size,
                    gpu_memory_utilization=self.vllm_gpu_memory_utilization,
                    max_num_seqs=self.args.per_device_train_batch_size
                    * self.vllm_tensor_parallel_size
                    * self.args.steps_per_generation,
                    max_model_len=max_model_len,
                    distributed_executor_backend="external_launcher",
                    seed=self.accelerator.process_index // self.vllm_tensor_parallel_size,
                    max_num_batched_tokens=4096,
                    model_impl=self.args.vllm_model_impl,
                    enable_sleep_mode=self.args.vllm_enable_sleep_mode,
                )
                # logprobs_mode only in vLLM >= 0.10
                if not _engine_params or "logprobs_mode" in _engine_params:
                    _llm_kwargs["logprobs_mode"] = "processed_logprobs"
                self.llm = LLM(**_llm_kwargs)
                if self.args.vllm_enable_sleep_mode:
                    self.llm.sleep(level=2)
            else:
                raise ValueError(f"vllm_mode must be either 'server' or 'colocate', got '{self.vllm_mode}'.")

            # vLLM specific sampling arguments
            self.guided_decoding_regex = args.vllm_guided_decoding_regex

            self._last_loaded_step = -1  # tag to avoid useless loading during grad accumulation

            # When using vLLM, the main process is responsible for loading the model weights. This can cause process
            # desynchronization and seems to lead to DeepSpeed hanging during initialization. To prevent this, we
            # synchronize all processes after vLLM has been fully initialized.
            self.accelerator.wait_for_everyone()
        else:
            generation_kwargs = {
                "max_new_tokens": self.max_completion_length,
                "do_sample": True,
                "pad_token_id": tokenizer.pad_token_id,
                "bos_token_id": tokenizer.bos_token_id,
                "eos_token_id": tokenizer.eos_token_id,
                "temperature": self.temperature,
                "top_p": self.top_p,
                "top_k": self.top_k,
                "min_p": self.min_p,
                "repetition_penalty": self.repetition_penalty,
                "cache_implementation": args.cache_implementation,
            }
            if args.generation_kwargs is not None:
                generation_kwargs.update(args.generation_kwargs)
            self.generation_config = GenerationConfig(**generation_kwargs)

            # Debug: log actual generation-related config
            try:
                rank = getattr(self.accelerator.state, "process_index", 0)
            except Exception:
                rank = 0
            if rank == 0:
                print(
                    "[GRPOTrainer] generation_config:"
                    f" max_completion_length={self.max_completion_length},"
                    f" max_new_tokens={self.generation_config.max_new_tokens},"
                    f" temperature={self.temperature}"
                )

        # Gradient accumulation requires scaled loss. Normally, loss scaling in the parent class depends on whether the
        # model accepts loss-related kwargs. Since we compute our own loss, this check is irrelevant. We set
        # self.model_accepts_loss_kwargs to False to enable scaling.
        self.model_accepts_loss_kwargs = False

        # Add tags to the model
        self.model.add_model_tags(self._tag_names)

        if self.ref_model is not None:
            if self.is_deepspeed_enabled:
                self.ref_model = prepare_deepspeed(self.ref_model, self.accelerator)
            elif self.is_fsdp_enabled:
                self.ref_model = prepare_fsdp(self.ref_model, self.accelerator)
            else:
                self.ref_model = self.accelerator.prepare_model(self.ref_model, evaluation_mode=True)

        if args.sync_ref_model:
            self.add_callback(SyncRefModelCallback(ref_model=self.ref_model, accelerator=self.accelerator))

        # One-time device mapping print to help debug rank↔GPU placement.
        # Controlled by debug_rollout_print_samples to avoid noisy logs.
        self._printed_rank_device_info = False
        if getattr(self.args, "debug_rollout_print_samples", 0) > 0:
            try:
                # Print from every rank once; this is the fastest way to spot misplacement (e.g., some ranks not on GPU0).
                print(f"{_debug_rank_device_prefix()} trainer_init use_vllm={self.use_vllm} vllm_mode={self.vllm_mode}")
            except Exception:
                pass

        for i, reward_func in enumerate(self.reward_funcs):
            if isinstance(reward_func, PreTrainedModel):
                if self.is_deepspeed_enabled:
                    self.reward_funcs[i] = prepare_deepspeed(reward_func, self.accelerator)
                else:
                    # set device placement to True to make `prepare_model` move `reward_func` to device when using fsdp
                    self.reward_funcs[i] = self.accelerator.prepare_model(
                        reward_func, evaluation_mode=True, device_placement=True
                    )

        # ---------------- Reward VLM：不预加载，每次 reward_infer 时临时加载到 GPU，用完立刻 del --------
        # 4bit bnb 模型不支持 .to("cpu") 迁移，所以采用"用时加载，用完即删"策略，
        # 确保训练 forward/backward 时 GPU 上没有 RM 的 16GB 占用。
        # self.reward_model = None 表示每次都从磁盘加载（利用 OS 页缓存，实际速度约 3-5s）。
        if self.reward_model_name_or_path is not None:
            self.reward_model = None   # 明确设为 None，每次 reward_infer 时临时加载
            self.reward_model_lazy_load = True
            print(f"{_debug_rank_device_prefix()} reward_model will be loaded on-demand (4bit bnb, no persistent GPU residency)")

        # 创建专用 gloo 通信组，用于 reward 结果的广播（不走 NCCL GPU 通道）
        self._reward_gloo_group = None
        if (
            self.reward_model_name_or_path is not None
            and torch.distributed.is_available()
            and torch.distributed.is_initialized()
        ):
            try:
                self._reward_gloo_group = torch.distributed.new_group(
                    ranks=list(range(torch.distributed.get_world_size())),
                    backend="gloo",
                )
                if self.accelerator.is_main_process:
                    print(f"[GRPOTrainer] reward gloo group created, world_size={torch.distributed.get_world_size()}")
            except Exception as _e:
                print(f"[GRPOTrainer] WARNING: failed to create gloo group: {_e}")

    def _set_signature_columns_if_needed(self):
        # If `self.args.remove_unused_columns` is True, non-signature columns are removed.
        # By default, this method sets `self._signature_columns` to the model's expected inputs.
        # In GRPOTrainer, we preprocess data, so using the model's signature columns doesn't work.
        # Instead, we set them to the columns expected by the `training_step` method, hence the override.
        if self._signature_columns is None:
            self._signature_columns = ["prompt", "image", "images"]

    # This method overrides `Trainer.get_train_dataloader` to support our custom batching strategy.
    # Instead of returning a standard per-step batch (i.e., `per_device_batch_size), our dataloader loads an
    # *generation* batch (i.e., `per_device_batch_size × steps_per_generation`). This allows us to generate completions
    # once every steps_per_generation step—rather than once per accumulation step—which is significantly more
    # efficient. The only change from the original implementation is multiplying the batch size by
    # `steps_per_generation`. Thus, `_prepare_inputs` is called with this *generation* batch, and it handles the
    # splitting internally.
    # Maintenance note: This method is a copy-paste of the original `Trainer.get_train_dataloader` with only one line
    # modification. As a result, some parts of the method aren't relevant to GRPO, but we keep them to stay one line
    # apart from the super method, ensuring easier maintenance in the future.
    def get_train_dataloader(self):
        if self.train_dataset is None:
            raise ValueError("Trainer: training requires a train_dataset.")

        train_dataset = self.train_dataset
        data_collator = self.data_collator
        if is_datasets_available() and isinstance(train_dataset, datasets.Dataset):
            train_dataset = self._remove_unused_columns(train_dataset, description="training")
        else:
            data_collator = self._get_collator_with_removed_columns(data_collator, description="training")

        dataloader_params = {
            "batch_size": self._train_batch_size * self.args.steps_per_generation,  # < this is the change
            "collate_fn": data_collator,
            "num_workers": self.args.dataloader_num_workers,
            "pin_memory": self.args.dataloader_pin_memory,
            "persistent_workers": self.args.dataloader_persistent_workers,
        }

        if not isinstance(train_dataset, torch.utils.data.IterableDataset):
            dataloader_params["sampler"] = self._get_train_sampler()
            dataloader_params["drop_last"] = self.args.dataloader_drop_last
            dataloader_params["worker_init_fn"] = partial(
                seed_worker, num_workers=self.args.dataloader_num_workers, rank=self.args.process_index
            )

            dataloader_params["prefetch_factor"] = self.args.dataloader_prefetch_factor

        return self.accelerator.prepare(DataLoader(train_dataset, **dataloader_params))

    def _get_train_sampler(self, dataset: Optional[Dataset] = None) -> Sampler:
        # Returns a sampler that
        # 1. ensures each prompt is repeated across multiple processes. This guarantees that identical prompts are
        #    distributed to different GPUs, allowing rewards to be computed and normalized correctly within each prompt
        #    group. Using the same seed across processes ensures consistent prompt assignment, preventing discrepancies
        #    in group formation.
        # 2. repeats the batch multiple times to allow reusing generations across multiple updates. Refer to
        #    _prepare_inputs to see how the generations are stored and reused.

        # In the following figure, the values are the prompt indices. The first row shows the first sampled batch, the
        # second row shows the second sampled batch, and so on.
        #
        #                                      |   GPU 0  |   GPU 1  |
        #
        #                 global_step   step    <-───>  num_generations=2
        #                                       <-───────> per_device_train_batch_size=3
        #  grad_accum    ▲  ▲  0          0     0   0   1   1   2   2   <- Generate for the first `steps_per_generation` (prompts 0 to 11); store the completions; use the first slice to compute the loss
        #     =2         ▼  |  0          1     3   3   4   4   5   5   <- Take the stored generations and use the second slice to compute the loss
        #                   |
        #                   |  1          2     6   6   7   7   8   8   <- Take the stored generations and use the third slice to compute the loss
        #  steps_per_gen=4  ▼  1          3     9   9  10  10  11  11   <- Take the stored generations and use the fourth slice to compute the loss
        #
        #                      2          4    12  12  13  13  14  14   <- Generate for the second `steps_per_generation` (prompts 12 to 23); store the completions; use the first slice to compute the loss
        #                      2          5    15  15  16  16  17  17   <- Take the stored generations and use the second slice to compute the loss
        #                                          ...
        if dataset is None:
            dataset = self.train_dataset
        return RepeatSampler(
            data_source=dataset,
            mini_repeat_count=self.num_generations,
            batch_size=self.args.generation_batch_size // self.num_generations,
            repeat_count=self.num_iterations * self.args.steps_per_generation,
            shuffle=self.shuffle_dataset,
            seed=self.args.seed,
        )

    def _get_eval_sampler(self, eval_dataset) -> Sampler:
        # See _get_train_sampler for an explanation of the sampler.
        return RepeatSampler(
            data_source=eval_dataset,
            mini_repeat_count=self.num_generations,
            seed=self.args.seed,
        )

    @profiling_decorator
    def _get_last_hidden_state(
        self,
        unwrapped_model,
        input_ids,
        attention_mask,
        logits_to_keep,
        pixel_values=None,
        image_grid_thw=None,
        pixel_attention_mask=None,
        image_sizes=None,
    ):
        if is_peft_model(unwrapped_model):
            unwrapped_model = unwrapped_model.base_model.model

        # Build model inputs - check if the model supports logits_to_keep (some models and VLMs don't)
        model_inputs = {"input_ids": input_ids, "attention_mask": attention_mask}

        # For Qwen models:
        if image_grid_thw is not None and pixel_values is not None:
            model_inputs["image_grid_thw"] = image_grid_thw
        # For Gemma, SmolVLM2, LLaVa-Next etc.:
        if pixel_values is not None:
            model_inputs["pixel_values"] = pixel_values
        # For SmolVLM2
        if pixel_attention_mask is not None:
            model_inputs["pixel_attention_mask"] = pixel_attention_mask
        # For LLaVa-Next
        if image_sizes is not None:
            model_inputs["image_sizes"] = image_sizes

        # Only add logits_to_keep if the model supports it
        if "logits_to_keep" in self.model_kwarg_keys:
            # We add 1 to `logits_to_keep` because the last logits of the sequence is later excluded
            model_inputs["logits_to_keep"] = logits_to_keep + 1

        model_inputs["use_cache"] = False  # only used in generation; set False to suppress warnings

        last_hidden_state = unwrapped_model.model(**model_inputs).last_hidden_state
        # Exclude the last value: it corresponds to the next token pred
        last_hidden_state = last_hidden_state[:, :-1, :]  # (B, L-1, H)
        # Only keep the last logits_to_keep. For model that support logits_to_keep, this is a no-op.
        last_hidden_state = last_hidden_state[:, -logits_to_keep:, :]  # (B, logits_to_keep, H)
        return last_hidden_state

    def get_high_entropy_mask(self, entropies: torch.Tensor, mask: torch.Tensor, threshold: float) -> torch.Tensor:
        """
        Returns a binary mask identifying tokens whose entropy exceeds a given quantile threshold.

        Args:
            entropies (`torch.Tensor`):
                Tensor of shape (batch_size, seq_len) with per-token entropy values.
            mask (`torch.Tensor`):
                Binary mask of the same shape as `entropies`, where `1` indicates valid tokens and `0` padding.
            threshold (`float`):
                Quantile threshold between `0.0` and `1.0` to select high-entropy tokens.

        Returns:
            `torch.Tensor`:
                Boolean mask of shape (batch_size, seq_len), where `True` indicates tokens with entropy >= threshold
                and `False` otherwise.
        """
        local = entropies[mask.bool()].float()

        # Use a negative pad_value as a sentinel because entropy values are always >= 0.
        # This guarantees that the sentinel cannot collide with any real entropy value.
        pad_value = -1e9

        # Pad across processes so that every rank has the same tensor length
        padded = self.accelerator.pad_across_processes(local, dim=0, pad_index=pad_value)
        gathered = self.accelerator.gather(padded)

        # Drop sentinel values (safe because no entropy can be negative)
        gathered = gathered[gathered != pad_value]

        if gathered.numel() == 0:
            return torch.zeros_like(entropies, dtype=torch.bool)

        entropy_threshold = torch.quantile(gathered, threshold)
        masked_entropies = entropies * mask.float()
        entropy_mask = masked_entropies >= entropy_threshold
        return entropy_mask & mask.bool()  # ensure padding tokens are always masked out

    @profiling_decorator
    @profiling_decorator
    def _get_per_token_logps_and_entropies(
        self,
        model,
        input_ids,
        attention_mask,
        logits_to_keep,
        batch_size=None,
        compute_entropy=False,
        pixel_values=None,
        image_grid_thw=None,
        num_images=None,
        pixel_attention_mask=None,
        image_sizes=None,
        token_type_ids=None,
    ) -> dict[str, Optional[torch.Tensor]]:
    # TODO
        """Compute log-probs and (optionally) entropies for each token."""
        
        # Qwen2-VL 特殊 Token 定义 (用于 Masking)
        # 151652: <|vision_start|>, 151653: <|vision_end|>, 151655: <|image_pad|>
        image_token_ids = {151652, 151653, 151655} 
        device = input_ids.device

        batch_size = batch_size or input_ids.size(0)  # Chunk inputs into smaller batches to reduce memory peak
        all_logps = []
        all_entropies = []
        
        # 这里 batch_size 默认等于 input_ids.size(0)，不再对视觉特征做手动 slicing，
        # 直接把 encode 阶段给出的 pixel_values / image_grid_thw 传给 Qwen2.5-VL，
        # 避免与内部 get_rope_index 的 image token 计算产生不一致。
        for start in range(0, input_ids.size(0), batch_size):
            input_ids_batch = input_ids[start : start + batch_size]
            attention_mask_batch = attention_mask[start : start + batch_size]

            # Build model inputs
            model_inputs = {"input_ids": input_ids_batch, "attention_mask": attention_mask_batch}

            if image_grid_thw is not None and pixel_values is not None:
                model_inputs["pixel_values"] = pixel_values
                model_inputs["image_grid_thw"] = image_grid_thw
            elif pixel_values is not None:
                model_inputs["pixel_values"] = pixel_values

            # 其他 VLM 参数
            if pixel_attention_mask is not None:
                model_inputs["pixel_attention_mask"] = pixel_attention_mask[start : start + batch_size]
            if image_sizes is not None:
                model_inputs["image_sizes"] = image_sizes[start : start + batch_size]
            if token_type_ids is not None:
                model_inputs["token_type_ids"] = token_type_ids[start : start + batch_size]

            # Only add logits_to_keep if the model supports it
            if "logits_to_keep" in self.model_kwarg_keys:
                model_inputs["logits_to_keep"] = logits_to_keep + 1

            model_inputs["use_cache"] = False 

            # Forward Pass
            # -------- Debug guard (只在出错前提供信息) --------
            # 如果 image_grid_thw 存在但当前 input_ids_batch 里完全没有 image_token_id，
            # 后续 get_rope_index 很可能会因为 token 与 grid 不一致而报错。
            if "image_grid_thw" in model_inputs:
                # image_token_id 来自 config，通常是 151655
                image_token_id = getattr(getattr(model, "config", None), "image_token_id", 151655)
                has_img_tok = (input_ids_batch == image_token_id).any().item()
                has_vision_start = (input_ids_batch == 151652).any().item()
                if not has_img_tok and model_inputs["image_grid_thw"].numel() > 0:
                    raise RuntimeError(
                        f"VLM alignment error before forward: image_grid_thw rows={model_inputs['image_grid_thw'].shape[0]} "
                        f"but no image_token_id({image_token_id}) found in input_ids_batch. "
                        f"has_vision_start(151652)={has_vision_start}, "
                        f"input_ids_batch_len={input_ids_batch.shape[1]}, "
                        f"attention_mask_sum={attention_mask_batch.sum(dim=1).tolist()}"
                    )

            logits = model(**model_inputs).logits
            
            # Exclude the last value
            logits = logits[:, :-1, :]  # (B, L-1, H)
            # Only keep the last logits_to_keep
            logits = logits[:, -logits_to_keep:, :]  # (B, logits_to_keep, H)
            
            # Temperature Scaling
            logits = logits / self.temperature

            # Labels (Completion IDs)
            completion_ids = input_ids_batch[:, -logits_to_keep:]
            
            # Compute Logprobs
            logps = selective_log_softmax(logits, completion_ids)  # (B, T)
            
            # --- 【关键修改】Mask Image Tokens ---
            # 找出 completion_ids 中属于图片特殊 token 的位置
            is_image_token = torch.isin(completion_ids, torch.tensor(list(image_token_ids), device=device))
            # 将这些位置的 logp 设为 0 (不产生梯度，不贡献 Loss)
            logps = logps.masked_fill(is_image_token, 0.0)
            
            all_logps.append(logps)

            if compute_entropy:
                with torch.no_grad():
                    entropies = entropy_from_logits(logits)
                    # 同样 Mask 掉 entropy
                    entropies = entropies.masked_fill(is_image_token, 0.0)
                all_entropies.append(entropies)

        logps = torch.cat(all_logps, dim=0)
        entropies = torch.cat(all_entropies, dim=0) if compute_entropy else None
        return logps, entropies
    # def _get_per_token_logps_and_entropies(
    #     self,
    #     model,
    #     input_ids,
    #     attention_mask,
    #     logits_to_keep,
    #     batch_size=None,
    #     compute_entropy=False,
    #     pixel_values=None,
    #     image_grid_thw=None,
    #     num_images=None,
    #     pixel_attention_mask=None,
    #     image_sizes=None,
    #     token_type_ids=None,
    # ) -> dict[str, Optional[torch.Tensor]]:
    #     """Compute log-probs and (optionally) entropies for each token."""
    #     batch_size = batch_size or input_ids.size(0)  # Chunk inputs into smaller batches to reduce memory peak
    #     all_logps = []
    #     all_entropies = []
    #     for start in range(0, input_ids.size(0), batch_size):
    #         input_ids_batch = input_ids[start : start + batch_size]
    #         attention_mask_batch = attention_mask[start : start + batch_size]

    #         # Build model inputs - check if the model supports logits_to_keep (some models and VLMs don't)
    #         model_inputs = {"input_ids": input_ids_batch, "attention_mask": attention_mask_batch}
    #         if image_grid_thw is not None and pixel_values is not None:
    #             rows_per_image = image_grid_thw.prod(dim=-1)
    #             rows_per_sample = torch.split(rows_per_image, num_images)
    #             rows_per_sample = torch.stack([s.sum() for s in rows_per_sample])
    #             cum_rows = torch.cat([torch.tensor([0], device=rows_per_sample.device), rows_per_sample.cumsum(0)])
    #             row_start, row_end = cum_rows[start].item(), cum_rows[start + batch_size].item()
    #             model_inputs["pixel_values"] = pixel_values[row_start:row_end]
    #             cum_imgs = torch.tensor([0] + num_images).cumsum(0)
    #             img_start, img_end = cum_imgs[start], cum_imgs[start + batch_size]
    #             model_inputs["image_grid_thw"] = image_grid_thw[img_start:img_end]
    #         elif pixel_values is not None:
    #             model_inputs["pixel_values"] = pixel_values[start : start + batch_size]
    #         if pixel_attention_mask is not None:
    #             model_inputs["pixel_attention_mask"] = pixel_attention_mask[start : start + batch_size]
    #         if image_sizes is not None:
    #             model_inputs["image_sizes"] = image_sizes[start : start + batch_size]
    #         if token_type_ids is not None:
    #             model_inputs["token_type_ids"] = token_type_ids[start : start + batch_size]

    #         # Only add logits_to_keep if the model supports it
    #         if "logits_to_keep" in self.model_kwarg_keys:
    #             # We add 1 to `logits_to_keep` because the last logits of the sequence is later excluded
    #             model_inputs["logits_to_keep"] = logits_to_keep + 1

    #         model_inputs["use_cache"] = False  # only used in generation; set False to suppress warnings

    #         logits = model(**model_inputs).logits
    #         # Exclude the last value: it corresponds to the next token pred
    #         logits = logits[:, :-1, :]  # (B, L-1, H)
    #         # Only keep the last logits_to_keep. For model that support logits_to_keep, this is a no-op.
    #         logits = logits[:, -logits_to_keep:, :]  # (B, logits_to_keep, H)
    #         # Divide logits by sampling temperature.
    #         # See https://huggingface.co/blog/the_n_implementation_details_of_rlhf_with_ppo#policy-training-implementation-details
    #         logits = logits / self.temperature

    #         completion_ids = input_ids_batch[:, -logits_to_keep:]
    #         logps = selective_log_softmax(logits, completion_ids)  # compute logprobs
    #         all_logps.append(logps)

    #         if compute_entropy:
    #             with torch.no_grad():
    #                 entropies = entropy_from_logits(logits)
    #             all_entropies.append(entropies)

    #     logps = torch.cat(all_logps, dim=0)
    #     entropies = torch.cat(all_entropies, dim=0) if compute_entropy else None
    #     return logps, entropies

    def _fix_param_name_to_vllm(self, name, extra_prefixes: Optional[list[str]] = None):
        extra_prefixes = extra_prefixes or []
        prefixes = ["_checkpoint_wrapped_module."] + extra_prefixes
        for prefix in prefixes:
            name = name.replace(prefix, "")
        return name

    def _sync_fsdp1_params_to_vllm(self, module: nn.Module, prefix: str = "", visited=None):
        """Memory-efficient post-order traversal of FSDP modules to extract full parameters and sync with vLLM."""
        # For FSDP1, we need to recurse into children and also use summon_full_params
        if visited is None:
            visited = set()
        for child_name, child_module in module.named_children():
            child_prefix = f"{prefix}.{child_name}" if prefix else child_name
            self._sync_fsdp1_params_to_vllm(
                child_module, prefix=child_prefix, visited=visited
            )  # recurse into the child

        if isinstance(module, FSDP):
            with FSDP.summon_full_params(module, recurse=False, writeback=False):
                for param_name, param in module.named_parameters():
                    full_name = f"{prefix}.{param_name}" if prefix else param_name
                    full_name = self._fix_param_name_to_vllm(full_name, extra_prefixes=["_fsdp_wrapped_module."])

                    if full_name in visited:
                        continue  # skip FSDP subtrees already traversed
                    visited.add(full_name)

                    if self.vllm_mode == "server" and self.accelerator.is_main_process:
                        self.vllm_client.update_named_param(full_name, param.data)
                    elif self.vllm_mode == "colocate":
                        llm_model = self.llm.llm_engine.model_executor.driver_worker.model_runner.model
                        llm_model.load_weights([(full_name, param.data)])

    def _sync_fsdp2_params_to_vllm(self, module: nn.Module):
        # For FSDP2, module.state_dict() already covers all parameters, so no need for recursion
        for name, param in module.state_dict().items():
            if param.is_cpu:
                param = param.to(torch.device("cuda"))
            param = param.full_tensor()

            if self.vllm_mode == "server" and self.accelerator.is_main_process:
                self.vllm_client.update_named_param(name, param)
            elif self.vllm_mode == "colocate":
                llm_model = self.llm.llm_engine.model_executor.driver_worker.model_runner.model
                llm_model.load_weights([(name, param)])

    @profiling_decorator
    def _move_model_to_vllm(self):
        # For DeepSpeed ZeRO-3 and FSDP, we need to gather all parameters before operations
        deepspeed_plugin = self.accelerator.state.deepspeed_plugin
        zero_stage_3 = deepspeed_plugin is not None and deepspeed_plugin.zero_stage == 3
        if zero_stage_3:
            import deepspeed

            gather_if_zero3 = deepspeed.zero.GatheredParameters
        else:
            gather_if_zero3 = nullcontext

        if is_peft_model(self.model):
            # With PEFT and FSDP/DeepSpeed ZeRO Stage 3, we must gather the full model at once before merging, as
            # merging adapters in a sharded manner is not supported.
            # TODO: does this work with FSDP?
            with gather_if_zero3(list(self.model.parameters())):
                self.model.merge_adapter()

                # Update vLLM weights while parameters are gathered
                if self.is_fsdp_enabled:  # note if using FSDP, gather_if_zero3 is nullcontext
                    # Update vLLM weights while parameters are gathered
                    # For PEFT with FSDP we need to use the memory efficient post-order traversal
                    fsdp_plugin = getattr(self.accelerator.state, "fsdp_plugin", None)
                    fsdp_version = getattr(fsdp_plugin, "fsdp_version", 1) if fsdp_plugin else 1
                    if fsdp_version == 1:
                        self._sync_fsdp1_params_to_vllm(
                            self.model
                        )  # use memory-efficient post-order traversal for FSDP
                    elif fsdp_version == 2:
                        self._sync_fsdp2_params_to_vllm(self.model)
                else:
                    # DeepSpeed ZeRO-3 with PEFT
                    for name, param in self.model.named_parameters():
                        # When using PEFT, we need to recover the original parameter name and discard some parameters
                        name = name.removeprefix("base_model.model.").replace(".base_layer", "")
                        if self.model.prefix in name:
                            continue
                        # When module to save, remove its prefix and discard the original module
                        if "original_module" in name:
                            continue
                        name = self._fix_param_name_to_vllm(name, extra_prefixes=["modules_to_save.default."])

                        if self.vllm_mode == "server" and self.accelerator.is_main_process:
                            self.vllm_client.update_named_param(name, param.data)
                        elif self.vllm_mode == "colocate":
                            llm_model = self.llm.llm_engine.model_executor.driver_worker.model_runner.model
                            llm_model.load_weights([(name, param.data)])
                # Unmerge adapters while parameters are still gathered
                self.model.unmerge_adapter()
                # Parameters will automatically be repartitioned when exiting the context
        else:
            # For non-PEFT models, simply gather (if needed) and update each parameter individually.
            if self.is_fsdp_enabled:
                fsdp_plugin = getattr(self.accelerator.state, "fsdp_plugin", None)
                fsdp_version = getattr(fsdp_plugin, "fsdp_version", 1) if fsdp_plugin else 1
                if fsdp_version == 1:
                    self._sync_fsdp1_params_to_vllm(self.model)  # use memory-efficient post-order traversal for FSDP
                elif fsdp_version == 2:
                    self._sync_fsdp2_params_to_vllm(self.model)
            else:
                for name, param in self.model.named_parameters():
                    name = self._fix_param_name_to_vllm(name)
                    with gather_if_zero3([param]):
                        if self.vllm_mode == "server" and self.accelerator.is_main_process:
                            self.vllm_client.update_named_param(name, param.data)
                        elif self.vllm_mode == "colocate":
                            llm_model = self.llm.llm_engine.model_executor.driver_worker.model_runner.model
                            llm_model.load_weights([(name, param.data)])

        # Reset cache on vLLM
        if self.vllm_mode == "server" and self.accelerator.is_main_process:
            self.vllm_client.reset_prefix_cache()
        elif self.vllm_mode == "colocate":
            self.llm.reset_prefix_cache()

    @profiling_decorator
    def _prepare_inputs(
        self, generation_batch: dict[str, Union[torch.Tensor, Any]]
    ) -> dict[str, Union[torch.Tensor, Any]]:
        # Prepares inputs for model training/evaluation by managing completion generation and batch handling.
        # During training:
        #   - Receives the local generation batch (Per-GPU batch size × steps per generation)
        #     from the modified training dataloader instead of the standard local batch
        #   - Generates completions once for the entire generation batch and splits it into batches of size
        #     `per_device_train_batch_size`
        #   - Buffers these completions and returns the appropriate slice for the current accumulation step
        #   - Optimizes by regenerating completions only periodically (every steps_per_generation * num_iterations)
        # During evaluation:
        #   - The input is treated as a standard local batch (no accumulation, no multiple iterations)
        #   - Completions are generated for each batch without buffering or reuse
        # Returns a single local batch in both cases.

        mode = "train" if self.model.training else "eval"
        if mode == "train":
            generate_every = self.args.steps_per_generation * self.num_iterations
            if self._step % generate_every == 0 or self._buffered_inputs is None:
                # self._buffered_inputs=None can occur when resuming from a checkpoint
                generation_batch = self._generate_and_score_completions(generation_batch)
                generation_batch = split_pixel_values_by_grid(generation_batch)
                generation_batch = shuffle_sequence_dict(generation_batch)
                generation_batches = split_tensor_dict(generation_batch, self.args.steps_per_generation)
                self._buffered_inputs = [unsplit_pixel_values_by_grid(batch) for batch in generation_batches]
            inputs = self._buffered_inputs[self._step % self.args.steps_per_generation]
            self._step += 1
        else:
            # In evaluation, there is neither batch grouping for generation, nor multiple iterations, hence
            # local generation batch == local eval batch
            inputs = self._generate_and_score_completions(generation_batch)
        return inputs

    @profiling_decorator
    def _calculate_rewards(self, inputs, prompts, completions, completion_ids_list):
        device = self.accelerator.device
        rewards_per_func = torch.zeros(len(prompts), len(self.reward_funcs), device=device)

        # Repeat all input columns (but "prompt", "completion", and "completion_ids") to match the num of generations
        keys = [key for key in inputs[0] if key not in ["prompt", "completion", "completion_ids"]]
        reward_kwargs = {key: [example[key] for example in inputs] for key in keys}

        # This allows for dynamic reward shaping based on training progress.
        reward_kwargs["trainer_state"] = self.state

        for i, (reward_func, reward_processing_class, reward_func_name) in enumerate(
            zip(self.reward_funcs, self.reward_processing_classes, self.reward_func_names)
        ):
            with profiling_context(self, reward_func_name):
                if isinstance(reward_func, nn.Module):  # Module (no PretrainedModel) for compat with compiled models
                    if is_conversational(inputs[0]):
                        messages = [{"messages": p + c} for p, c in zip(prompts, completions)]
                        texts = [
                            apply_chat_template(x, reward_processing_class, **self.chat_template_kwargs)["text"]
                            for x in messages
                        ]
                    else:
                        texts = [p + c for p, c in zip(prompts, completions)]
                    reward_inputs = reward_processing_class(
                        text=texts, return_tensors="pt", padding=True, padding_side="right", add_special_tokens=False
                    )
                    reward_inputs = super()._prepare_inputs(reward_inputs)
                    with torch.inference_mode():
                        rewards_per_func[:, i] = reward_func(**reward_inputs).logits[:, 0]  # Shape (B*G,)
                else:
                    output_reward_func = reward_func(
                        prompts=prompts, completions=completions, completion_ids=completion_ids_list, **reward_kwargs
                    )
                    # Convert None values to NaN
                    output_reward_func = [reward if reward is not None else torch.nan for reward in output_reward_func]

                    rewards_per_func[:, i] = torch.tensor(output_reward_func, dtype=torch.float32, device=device)

        # If all reward functions return None for a given row, issue a detailed warning
        if torch.isnan(rewards_per_func).all(dim=1).any():
            nan_row_idx = torch.isnan(rewards_per_func).all(dim=1).nonzero(as_tuple=True)[0][0]
            row_reward_kwargs = {
                key: value[nan_row_idx] for key, value in reward_kwargs.items() if key != "trainer_state"
            }
            row_reward_kwargs["prompt"] = prompts[nan_row_idx]
            row_reward_kwargs["completion"] = completions[nan_row_idx]
            safe_kwargs = truncate_long_strings(row_reward_kwargs)
            
            logger.warning(
                f"All reward functions returned None for the following kwargs:\n{safe_kwargs}\n"
                "Please ensure that at least one reward function returns a valid reward."
            )

        # Gather the reward per function: this part is crucial, because the rewards are normalized per group and the
        # completions may be distributed across processes
        rewards_per_func = gather(rewards_per_func)
        return rewards_per_func

    def _generate_single_turn(self, prompts: list):
        device = self.accelerator.device

        # Stage marker: helps debug rank↔GPU placement and where ranks spend time.
        if (
            getattr(self.args, "debug_rollout_print_samples", 0) > 0
            and (self.state.global_step % max(1, getattr(self.args, "debug_rollout_print_every", 50)) == 0)
        ):
            try:
                print(
                    f"{_debug_rank_device_prefix()} stage=rollout_enter "
                    f"step={self.state.global_step} batch={len(prompts)} use_vllm={self.use_vllm} mode={self.vllm_mode}"
                )
            except Exception:
                pass

        # Generate completions using either vLLM or regular generation
        if self.use_vllm:
            if self.vllm_mode == "colocate" and self.args.vllm_enable_sleep_mode:
                # wake up colocated vLLM instances if needed
                torch.cuda.empty_cache()  # required to avoid OOM in some cases
                self.llm.wake_up(tags=["weights"])

            # First, update the vLLM weights if needed
            if self.state.global_step != self._last_loaded_step:
                _t_sync0 = time.time()
                self._move_model_to_vllm()
                _t_sync1 = time.time()
                if (
                    self.accelerator.is_main_process
                    and getattr(self.args, "debug_rollout_print_samples", 0) > 0
                    and (self.state.global_step % max(1, getattr(self.args, "debug_rollout_print_every", 50)) == 0)
                ):
                    print(
                        f"[vLLM.weight_sync] step={self.state.global_step} "
                        f"time={(_t_sync1 - _t_sync0):.2f}s"
                    )
                self._last_loaded_step = self.state.global_step

            # Generate completions using vLLM: gather all prompts and use them in a single call in the main process
            if self.vllm_mode == "server":
                # If prompts are conversational/multimodal, use the iterative "infer-style" generator so that
                # we get back a full conversation (with potential code-rendered images) instead of token ids.
                # This keeps the downstream VLM reward/tokenization pipeline consistent with the HF path.
                if is_conversational({"prompt": prompts[0]}):
                    from .parallel_generate_vlm_vllm import parallel_iterative_mm_generate_vllm_compatible

                    all_prompts = gather_object(prompts)
                    if self.accelerator.is_main_process:
                        with profiling_context(self, "vLLM.generate_iterative"):
                            _t0 = time.time()
                            _, updated_messages = parallel_iterative_mm_generate_vllm_compatible(
                                model=None,
                                processor=self.processing_class,
                                messages_batch=copy.deepcopy(all_prompts),
                                use_vllm=True,
                                vllm_client=self.vllm_client,
                                num_generations=self.num_generations,
                                max_steps=4,
                                max_new_tokens=self.max_completion_length,
                                temperature=self.temperature,
                                top_p=self.top_p,
                                top_k=-1 if self.top_k is None else self.top_k,
                                min_p=0.0 if self.min_p is None else self.min_p,
                            )
                            _dt = time.time() - _t0
                        if (
                            getattr(self.args, "debug_rollout_print_samples", 0) > 0
                            and (self.state.global_step % max(1, getattr(self.args, "debug_rollout_print_every", 50)) == 0)
                        ):
                            k = min(getattr(self.args, "debug_rollout_print_samples", 0), len(updated_messages))
                            print(
                                f"[vLLM.generate_iterative] step={self.state.global_step} "
                                f"batch={len(updated_messages)} time={_dt:.2f}s showing={k}"
                            )
                            # Best-effort: also show a few decoded assistant texts
                            try:
                                for i in range(k):
                                    assistant = updated_messages[i][-1].get("content", [])
                                    txt = ""
                                    for seg in assistant:
                                        if isinstance(seg, dict) and seg.get("type") == "text":
                                            txt += seg.get("text", "")
                                    txt = (txt or "")[:300].replace("\n", "\\n")
                                    print(f"[vLLM.generate_iterative][{i}] text={txt}")
                            except Exception:
                                pass
                        payload = updated_messages
                    else:
                        payload = None

                    obj_list = [payload]
                    broadcast_object_list(obj_list, from_process=0)
                    all_messages = obj_list[0]

                    process_slice = slice(
                        self.accelerator.process_index * len(prompts),
                        (self.accelerator.process_index + 1) * len(prompts),
                    )
                    return all_messages[process_slice]

                # Non-conversational prompts: keep the fast token-id generation path.
                all_prompts = gather_object(prompts)

                if self.accelerator.is_main_process:
                    # Since 'prompts' contains 'num_generations' duplicates, we first take unique prompts, and generate
                    # num_generations outputs for each one. This is faster than generating outputs for each duplicate
                    # prompt individually.
                    ordered_set_of_prompts = all_prompts[:: self.num_generations]

                    sampling_params = {
                        "n": self.num_generations,
                        "repetition_penalty": self.repetition_penalty,
                        "temperature": self.temperature,
                        "top_p": self.top_p,
                        "top_k": -1 if self.top_k is None else self.top_k,
                        "min_p": 0.0 if self.min_p is None else self.min_p,
                        "max_tokens": self.max_completion_length,
                        "truncate_prompt_tokens": self.max_prompt_length,
                        "guided_decoding_regex": self.guided_decoding_regex,
                        "generation_kwargs": self.args.generation_kwargs,
                    }
                    with profiling_context(self, "vLLM.generate"):
                        _t0 = time.time()
                        if self.rollout_func is not None:
                            if is_conversational({"prompt": ordered_set_of_prompts[0]}):
                                ordered_set_of_prompts = [
                                    apply_chat_template(
                                        {"prompt": p}, self.processing_class, **self.chat_template_kwargs
                                    )["prompt"]
                                    for p in ordered_set_of_prompts
                                ]
                            output = self.rollout_func(
                                ordered_set_of_prompts,
                                self.args,
                                self.processing_class,
                            )
                        else:
                            if is_conversational({"prompt": ordered_set_of_prompts[0]}):
                                ordered_set_of_prompts = [
                                    apply_chat_template(
                                        {"prompt": p}, self.processing_class, **self.chat_template_kwargs
                                    )["prompt"]
                                    for p in ordered_set_of_prompts
                                ]
                            output = self.vllm_client.generate(prompts=ordered_set_of_prompts, **sampling_params)
                        _dt = time.time() - _t0
                        if (
                            self.accelerator.is_main_process
                            and getattr(self.args, "debug_rollout_print_samples", 0) > 0
                            and (self.state.global_step % max(1, getattr(self.args, "debug_rollout_print_every", 50)) == 0)
                        ):
                            k = min(getattr(self.args, "debug_rollout_print_samples", 0), len(ordered_set_of_prompts))
                            print(f"[vLLM.generate] step={self.state.global_step} unique_prompts={len(ordered_set_of_prompts)} "
                                  f"n={self.num_generations} time={_dt:.2f}s showing={k}")
                            for i in range(k):
                                p = (ordered_set_of_prompts[i] or "")[:300].replace("\n", "\\n")
                                print(f"[vLLM.generate][{i}] prompt={p}")
                            # Also show a few generated texts (decode from completion_ids).
                            try:
                                tokenizer = getattr(self.processing_class, "tokenizer", None)
                                if tokenizer is not None:
                                    comp_ids = output.get("completion_ids", [])
                                    kk = min(k, len(comp_ids))
                                    for i in range(kk):
                                        t = tokenizer.decode(
                                            comp_ids[i],
                                            skip_special_tokens=False,
                                            clean_up_tokenization_spaces=False,
                                        )
                                        t = (t or "")[:300].replace("\n", "\\n")
                                        print(f"[vLLM.generate][{i}] text={t}")
                            except Exception:
                                pass
                        required_keys = {"prompt_ids", "completion_ids", "logprobs"}
                        extra_fields = {k: v for k, v in output.items() if k not in required_keys}
                        payload = (output["prompt_ids"], output["completion_ids"], output["logprobs"], extra_fields)
                else:
                    payload = None

                obj_list = [payload]
                broadcast_object_list(obj_list, from_process=0)
                all_prompt_ids, all_completion_ids, all_logprobs, all_extra_fields = obj_list[0]

                all_prompt_ids = [ids for ids in all_prompt_ids for _ in range(self.num_generations)]

                process_slice = slice(
                    self.accelerator.process_index * len(prompts),
                    (self.accelerator.process_index + 1) * len(prompts),
                )
                prompt_ids = all_prompt_ids[process_slice]
                completion_ids = all_completion_ids[process_slice]
                logprobs = all_logprobs[process_slice]

                extra_fields = {}
                for key, values in all_extra_fields.items():
                    if isinstance(values, list):
                        extra_fields[key] = values[process_slice]
                    else:
                        extra_fields[key] = values

            # Generate completions using colocated vLLM instances: each device holds vLLM copy and work on their own batch of prompts
            elif self.vllm_mode == "colocate":
                if self.guided_decoding_regex:
                    guided_decoding = GuidedDecodingParams(regex=self.guided_decoding_regex)
                else:
                    guided_decoding = None

                generation_kwargs = {
                    "n": 1,  # vLLM on each GPU generates only 1 in colocate mode
                    "repetition_penalty": self.repetition_penalty,
                    "temperature": self.temperature,
                    "top_p": self.top_p,
                    "top_k": -1 if self.top_k is None else self.top_k,
                    "min_p": 0.0 if self.min_p is None else self.min_p,
                    "max_tokens": self.max_completion_length,
                    "truncate_prompt_tokens": self.max_prompt_length,
                    "guided_decoding": guided_decoding,
                    "logprobs": 0,  # only return the logprob of the generated token
                }
                if self.args.generation_kwargs is not None:
                    generation_kwargs.update(self.args.generation_kwargs)
                sampling_params = SamplingParams(**generation_kwargs)

                if self.vllm_tensor_parallel_size > 1:
                    # Gather prompts from all ranks in the TP group and flatten.
                    # Each rank starts with its own prompts; after gathering, all ranks see the full group set.
                    orig_size = len(prompts)
                    gathered_prompts = [None for _ in range(self.vllm_tensor_parallel_size)]
                    torch.distributed.all_gather_object(gathered_prompts, prompts, group=self.tp_group)
                    all_prompts = [p for sublist in gathered_prompts for p in sublist]
                else:
                    all_prompts = prompts

                if self.args.vllm_enable_sleep_mode:
                    self.llm.wake_up(tags=["kv_cache"])

                _is_conv = is_conversational({"prompt": prompts[0]})

                # colocate + conversational：vLLM 0.9.x 的 llm.chat() 不支持 PIL Image，
                # 改用 apply_chat_template 转成文本 prompt + TextPrompt(multi_modal_data) 传图片。
                if _is_conv:
                    from qwen_vl_utils import process_vision_info
                    from vllm.inputs.data import TextPrompt
                    gen_inputs = []
                    for p in all_prompts:
                        text = self.processing_class.apply_chat_template(
                            p, tokenize=False, add_generation_prompt=True
                        )
                        img_inputs, _ = process_vision_info([p])
                        if img_inputs:
                            gen_inputs.append(TextPrompt(prompt=text, multi_modal_data={"image": img_inputs}))
                        else:
                            gen_inputs.append(text)
                else:
                    gen_inputs = all_prompts

                _t_gen = time.time()
                with profiling_context(self, "vLLM.generate"):
                    all_outputs = self.llm.generate(gen_inputs, sampling_params=sampling_params, use_tqdm=False)
                _dt_gen = time.time() - _t_gen

                all_prompt_ids = [output.prompt_token_ids for output in all_outputs]
                all_completion_ids = [output.token_ids for outputs in all_outputs for output in outputs.outputs]
                all_logprobs = [
                    [next(iter(lp.values())).logprob for lp in output.logprobs]
                    for outputs in all_outputs
                    for output in outputs.outputs
                ]

                # 打印 infer 时间和样本（每个 rank 独立打印）
                _should_print = (
                    getattr(self.args, "debug_rollout_print_samples", 0) > 0
                    and (self.state.global_step % max(1, getattr(self.args, "debug_rollout_print_every", 50)) == 0)
                )
                if _should_print:
                    _rank = self.accelerator.process_index
                    tokenizer = getattr(self.processing_class, "tokenizer", self.processing_class)
                    _k = min(getattr(self.args, "debug_rollout_print_samples", 0), len(all_completion_ids))
                    print(f"[vLLM.colocate] rank={_rank} step={self.state.global_step} "
                          f"batch={len(all_outputs)} time={_dt_gen:.1f}s showing={_k}")
                    for _si in range(_k):
                        _text = tokenizer.decode(
                            all_completion_ids[_si], skip_special_tokens=True,
                            clean_up_tokenization_spaces=False
                        )
                        _preview = (_text or "")[:200].replace("\n", "\\n")
                        print(f"  [{_si}] {_preview}")

                if self.vllm_tensor_parallel_size > 1:
                    # Slice completions for this rank within its TP group.
                    local_rank_in_group = torch.distributed.get_rank(group=self.tp_group)
                    tp_slice = slice(local_rank_in_group * orig_size, (local_rank_in_group + 1) * orig_size)
                    prompt_ids = all_prompt_ids[tp_slice]
                    completion_ids = all_completion_ids[tp_slice]
                    logprobs = all_logprobs[tp_slice]
                    local_prompts = all_prompts[tp_slice] if _is_conv else None
                else:
                    prompt_ids = all_prompt_ids
                    completion_ids = all_completion_ids
                    logprobs = all_logprobs
                    local_prompts = all_prompts if _is_conv else None

                extra_fields = {}  # No extra fields for colocate mode

                if self.args.vllm_enable_sleep_mode:
                    self.llm.sleep(level=2)

                # colocate + conversational：把 token ids 解码成文本，重建 messages 结构，
                # 使 _generate_and_score_completions 可以统一处理。
                if _is_conv and local_prompts is not None:
                    tokenizer = getattr(self.processing_class, "tokenizer", self.processing_class)
                    updated_messages = []
                    for prompt_conv, comp_ids in zip(local_prompts, completion_ids):
                        comp_text = tokenizer.decode(
                            comp_ids, skip_special_tokens=False, clean_up_tokenization_spaces=False
                        )
                        comp_text = comp_text.replace("<|endoftext|>", "").replace("<|im_end|>", "").strip()
                        msg = copy.deepcopy(prompt_conv)
                        msg.append({"role": "assistant", "content": [{"type": "text", "text": comp_text}]})
                        updated_messages.append(msg)
                    return updated_messages

        elif self.use_transformers_paged:
            processor_kwargs = {
                "max_length": self.max_prompt_length,
                "truncation": True,
                "add_special_tokens": False,
            }
            if is_conversational({"prompt": prompts[0]}):
                processor_outputs = self.processing_class.apply_chat_template(
                    conversation=prompts,
                    **processor_kwargs,
                    add_generation_prompt=True,
                    tokenize=True,
                    return_dict=True,
                    **self.chat_template_kwargs,
                )
            else:
                processor_outputs = self.processing_class(text=prompts, **processor_kwargs)

            with (
                profiling_context(self, "transformers.generate_batch"),
                unwrap_model_for_generation(
                    self.model_wrapped, self.accelerator, gather_deepspeed3_params=self.args.ds3_gather_for_generation
                ) as unwrapped_model,
                torch.no_grad(),
                FSDP.summon_full_params(self.model_wrapped, recurse=False) if self.is_fsdp_enabled else nullcontext(),
            ):
                # Cast to the appropriate dtype based on training configuration
                if self.args.bf16:
                    unwrapped_model.to(torch.bfloat16)
                elif self.args.fp16:
                    unwrapped_model.to(torch.float16)
                with torch.inference_mode():
                    # Continuous batching API expects 'inputs' arg only
                    all_outputs = unwrapped_model.generate_batch(
                        processor_outputs["input_ids"], generation_config=self.generation_config, progress_bar=False
                    )
                    unwrapped_model.train()  # restore training mode, as generate_batch forces eval mode
            completion_ids = [output.generated_tokens for output in all_outputs.values()]
            prompt_ids = processor_outputs["input_ids"]
            logprobs = None  # not used in this case
            extra_fields = {}  # No extra fields for paged mode

        else:
            # Regular generation path
            processor_kwargs = {
                "return_tensors": "pt",
                "padding": True,
                "padding_side": "left",
                "max_length": self.max_prompt_length,
                "truncation": True,
                "add_special_tokens": False,
            }
            if is_conversational({"prompt": prompts[0]}):
                # 对话+多模态分支：使用并行迭代多步推理（代码→渲染图→回喂→继续）
                with (
                    profiling_context(self, "transformers.generate"),
                    unwrap_model_for_generation(
                        self.model_wrapped,
                        self.accelerator,
                        gather_deepspeed3_params=self.args.ds3_gather_for_generation,
                    ) as unwrapped_model,
                    torch.no_grad(),
                    FSDP.summon_full_params(self.model_wrapped, recurse=False) if self.is_fsdp_enabled else nullcontext(),
                ):
                    completions_text, updated_messages = parallel_iterative_mm_generate(
                        unwrapped_model,
                        self.processing_class,
                        copy.deepcopy(prompts),
                        max_steps=10,
                        max_new_tokens=self.generation_config.max_new_tokens,
                        temperature=self.temperature,
                    )

                return updated_messages

                # # 从 updated_messages 构建包含图片 token 的 completion_ids
                # prompt_ids = []
                # completion_ids = []
                # image_token_positions = []  # 记录每个样本中图片 token 的位置

                # for i in range(len(prompts)):
                #     # 提取 assistant 部分（最后一个 role='assistant' 的 turn）
                #     assistant_content = updated_messages[i][-1]["content"]
                #     # for turn in reversed(updated_messages[i]):
                #     #     if turn.get("role") == "assistant":
                #     #         assistant_content = turn.get("content", [])
                #     #         break
                    
                #     # 编码 prompt 部分
                #     prompt_enc = self.processing_class.apply_chat_template(
                #         conversation=[prompts[i]],
                #         **processor_kwargs,
                #         add_generation_prompt=True,
                #         tokenize=True,
                #         return_dict=True,
                #         **self.chat_template_kwargs,
                #     )
                #     prompt_ids_tensor = prompt_enc["input_ids"][0]
                #     prompt_mask_tensor = prompt_enc["attention_mask"][0]
                #     prompt_ids_i = prompt_ids_tensor[prompt_mask_tensor.bool()].tolist()
                #     prompt_ids.append(prompt_ids_i)

                #     # if assistant_content is None:
                #     #     # 如果没有 assistant content，使用纯文本
                #     #     tokenizer = self.processing_class.tokenizer
                #     #     comp_ids = tokenizer(
                #     #         text=completions_text[i],
                #     #         add_special_tokens=False,
                #     #     )["input_ids"]
                #     #     completion_ids.append(comp_ids)
                #     #     image_token_positions.append([])
                #     #     continue

                #     # 编码完整的 updated_message（包含 assistant 和图片）
                #     full_enc = self.processing_class.apply_chat_template(
                #         conversation=[updated_messages[i]],
                #         **processor_kwargs,
                #         add_generation_prompt=False,
                #         tokenize=True,
                #         return_dict=True,
                #         **self.chat_template_kwargs,
                #     )
                #     full_ids = full_enc["input_ids"][0]
                #     full_mask = full_enc["attention_mask"][0]

                #     # 提取 completion 部分（从 prompt 之后开始）
                #     prompt_len = len(prompt_ids_i)
                #     comp_mask = full_mask[prompt_len:]
                #     comp_ids = full_ids[prompt_len:prompt_len + comp_mask.sum().item()].tolist()
                #     completion_ids.append(comp_ids)

                #     # 识别图片 token 的位置：通过对比纯文本版本
                #     text_only_content = [seg for seg in assistant_content if seg.get("type") == "text"]
                #     img_positions = []

                #     import pdb; pdb.set_trace()
                    
                #     if len(text_only_content) < len(assistant_content):
                #         # 有图片，需要找出图片 token 的位置
                #         # 构建只包含文本的 assistant content
                #         text_only_msg = copy.deepcopy(updated_messages[i])
                #         for turn in text_only_msg:
                #             if turn.get("role") == "assistant":
                #                 turn["content"] = text_only_content
                #                 break
                        
                #         # 编码纯文本版本
                #         text_only_enc = self.processing_class.apply_chat_template(
                #             conversation=[text_only_msg],
                #             **processor_kwargs,
                #             add_generation_prompt=False,
                #             tokenize=True,
                #             return_dict=True,
                #             **self.chat_template_kwargs,
                #         )
                #         text_only_ids = text_only_enc["input_ids"][0]
                #         text_only_mask = text_only_enc["attention_mask"][0]
                #         text_only_comp_ids = text_only_ids[prompt_len:prompt_len + text_only_mask[prompt_len:].sum().item()].tolist()
                        
                #         # 找出图片 token 的位置（comp_ids 中多出来的部分）
                #         text_len = len(text_only_comp_ids)
                #         full_len = len(comp_ids)
                #         if full_len > text_len:
                #             # 图片 token 在文本之后
                #             img_positions = list(range(text_len, full_len))
                #         else:
                #             # 可能图片 token 插入在文本中间，逐段对比
                #             # 简化处理：如果长度相同但内容不同，说明图片被编码为特殊 token
                #             # 这里假设图片 token 总是在最后
                #             img_positions = []
                #     else:
                #         # 没有图片，图片 token 位置为空
                #         img_positions = []
                    
                #     image_token_positions.append(img_positions)

                # logprobs = None
                # extra_fields = {"image_token_positions": image_token_positions}  # 传递图片 token 位置信息
                
            # else:
            #     generate_inputs = self.processing_class(text=prompts, **processor_kwargs)
            # generate_inputs = super()._prepare_inputs(generate_inputs)

            # with (
            #     profiling_context(self, "transformers.generate"),
            #     unwrap_model_for_generation(
            #         self.model_wrapped, self.accelerator, gather_deepspeed3_params=self.args.ds3_gather_for_generation
            #     ) as unwrapped_model,
            #     torch.no_grad(),
            #     FSDP.summon_full_params(self.model_wrapped, recurse=False) if self.is_fsdp_enabled else nullcontext(),
            # ):
            #     prompt_completion_ids = unwrapped_model.generate(
            #         **generate_inputs, generation_config=self.generation_config, disable_compile=True
            #     )
            # # Compute prompt length and extract completion ids
            # prompt_ids, prompt_mask = generate_inputs["input_ids"], generate_inputs["attention_mask"]
            # prompt_length = prompt_ids.size(1)
            # completion_ids = prompt_completion_ids[:, prompt_length:]

            # # Mask everything after the first EOS token
            # is_eos = completion_ids == self.eos_token_id
            # eos_idx = torch.full((is_eos.size(0),), is_eos.size(1), dtype=torch.long, device=device)
            # eos_idx[is_eos.any(dim=1)] = is_eos.int().argmax(dim=1)[is_eos.any(dim=1)]
            # sequence_indices = torch.arange(is_eos.size(1), device=device).expand(is_eos.size(0), -1)
            # completion_mask = (sequence_indices <= eos_idx.unsqueeze(1)).int()
            # prompt_ids = [p[m].tolist() for p, m in zip(prompt_ids, prompt_mask.bool())]
            # completion_ids = [c[m].tolist() for c, m in zip(completion_ids, completion_mask.bool())]
            # logprobs = None  # not used in this case
            # extra_fields = {}  # No extra fields for non-rollout_func paths

        return prompt_ids, completion_ids, logprobs, extra_fields

    def _generate(self, prompts: list):
        device = self.accelerator.device
        mode = "train" if self.model.training else "eval"

        # prompt_ids, completion_ids, logprobs, extra_fields = self._generate_single_turn(prompts)
        messages = self._generate_single_turn(prompts)
        return messages

        # # Get completion length per sequence, used for logging
        # prompt_lengths = torch.tensor([len(ids) for ids in prompt_ids], device=device)
        # completion_lengths = torch.tensor([len(ids) for ids in completion_ids], device=device)
        # agg_prompt_lengths = self.accelerator.gather(prompt_lengths)
        # agg_completion_lengths = self.accelerator.gather(completion_lengths)
        # total_prompt_tokens = agg_prompt_lengths.sum()
        # total_completion_tokens = agg_completion_lengths.sum()  # = num_items_in_batch, required for the DAPO loss

        # # Log the metrics
        # if mode == "train":
        #     self.state.num_input_tokens_seen += (total_prompt_tokens + total_completion_tokens).item()
        # self._metrics[mode]["num_tokens"] = [self.state.num_input_tokens_seen]

        # # Log completion lengths, mean, min, max
        # self._metrics[mode]["completions/mean_length"].append(agg_completion_lengths.float().mean().item())
        # self._metrics[mode]["completions/min_length"].append(agg_completion_lengths.float().min().item())
        # self._metrics[mode]["completions/max_length"].append(agg_completion_lengths.float().max().item())

        # # Identify sequences that terminated with EOS and log their lengths
        # eos_and_pad = [self.eos_token_id, self.pad_token_id]
        # is_truncated = torch.tensor([ids[-1] not in eos_and_pad for ids in completion_ids], device=device)
        # agg_is_truncated = self.accelerator.gather(is_truncated)
        # self._metrics[mode]["completions/clipped_ratio"].append(agg_is_truncated.float().mean().item())
        # term_completion_lengths = agg_completion_lengths[~agg_is_truncated]
        # if len(term_completion_lengths) == 0:  # edge case where no terminated sequences are found
        #     term_completion_lengths = torch.zeros(1, device=device)
        # self._metrics[mode]["completions/mean_terminated_length"].append(term_completion_lengths.float().mean().item())
        # self._metrics[mode]["completions/min_terminated_length"].append(term_completion_lengths.float().min().item())
        # self._metrics[mode]["completions/max_terminated_length"].append(term_completion_lengths.float().max().item())

        # return prompt_ids, completion_ids, total_completion_tokens, logprobs, extra_fields

    # def get_logps_new(self, model, messages):
    #     """
    #     计算 messages 中 assistant 部分每个 token 的 logp。
        
    #     Args:
    #         model: 模型
    #         messages: List of messages, each containing user and assistant content (may include images)
        
    #     Returns:
    #         logps: Tensor of shape (B, T) where T is the max completion length, 
    #                containing logprobs for assistant tokens. Image token logps are set to 0.
    #     """
    #     import pdb; pdb.set_trace()
    #     device = self.accelerator.device
    #     batch_size = len(messages)
        
    #     # Step 1: Encode each message and extract prompt/completion boundaries
    #     prompt_lengths = []
    #     completion_ids_list = []
    #     image_token_positions_list = []
    #     all_full_inputs = []
        
    #     processor_kwargs = {
    #         "return_tensors": "pt",
    #         "padding": True,
    #         "padding_side": "left",
    #         "max_length": self.max_prompt_length,
    #         "truncation": True,
    #         "add_special_tokens": False,
    #     }
        
    #     for i, msg in enumerate(messages):

    #         assistant_content = msg[-1]["content"]
    #         user_only_msg = [msg[0]]
            
    #         prompt_enc = self.processing_class.apply_chat_template(
    #             conversation=[user_only_msg],
    #             **processor_kwargs,
    #             add_generation_prompt=True,
    #             tokenize=True,
    #             return_dict=True,
    #             **self.chat_template_kwargs,
    #         )
    #         prompt_ids_full = prompt_enc["input_ids"][0]
    #         prompt_mask_full = prompt_enc["attention_mask"][0]
    #         prompt_len = prompt_mask_full.sum().item()
            
    #         # Encode full message (user + assistant with images)
    #         full_enc = self.processing_class.apply_chat_template(
    #             conversation=[msg],
    #             **processor_kwargs,
    #             add_generation_prompt=False,
    #             tokenize=True,
    #             return_dict=True,
    #             **self.chat_template_kwargs,
    #         )
    #         full_ids = full_enc["input_ids"][0]
    #         full_mask = full_enc["attention_mask"][0]
            
    #         # Extract completion part
    #         comp_mask = full_mask[prompt_len:]
    #         comp_ids = full_ids[prompt_len:prompt_len + comp_mask.sum().item()].tolist()
    #         completion_ids_list.append(comp_ids)
    #         prompt_lengths.append(prompt_len)
            

    #         # 151652 and 151653 and 151655 are image tokens, find the positions of them
    #         img_positions = [i for i, id in enumerate(comp_ids) if id in [151652, 151653, 151655]]
            
    #         image_token_positions_list.append(img_positions)
    #         all_full_inputs.append({
    #             "input_ids": full_ids,
    #             "attention_mask": full_mask,
    #             "pixel_values": full_enc.get("pixel_values"),
    #             "image_grid_thw": full_enc.get("image_grid_thw"),
    #             "pixel_attention_mask": full_enc.get("pixel_attention_mask"),
    #             "image_sizes": full_enc.get("image_sizes"),
    #         })
        
    #     # Step 2: Batch process all messages through model
    #     # Find max sequence length
    #     max_seq_len = max(
    #         inp["input_ids"].size(0) if hasattr(inp["input_ids"], "size") else len(inp["input_ids"])
    #         for inp in all_full_inputs if inp["input_ids"] is not None
    #     )
    #     if max_seq_len == 0:
    #         # No valid inputs
    #         return torch.zeros(batch_size, 0, device=device)
        
    #     # Pad inputs and track padding lengths
    #     batched_input_ids = []
    #     batched_attention_mask = []
    #     batched_pixel_values = []
    #     batched_image_grid_thw = []
    #     batched_num_images = []
    #     padding_lengths = []  # Track padding length for each sample
        
    #     for inp in all_full_inputs:
            
    #         ids = inp["input_ids"].to(device) if isinstance(inp["input_ids"], torch.Tensor) else torch.tensor(inp["input_ids"], device=device)
    #         mask = inp["attention_mask"].to(device) if isinstance(inp["attention_mask"], torch.Tensor) else torch.tensor(inp["attention_mask"], device=device)
            
    #         # Left pad
    #         pad_len = max_seq_len - ids.size(0)
    #         if pad_len > 0:
    #             ids = torch.cat([torch.zeros(pad_len, dtype=ids.dtype, device=device) + self.pad_token_id, ids])
    #             mask = torch.cat([torch.zeros(pad_len, dtype=mask.dtype, device=device), mask])
            
    #         padding_lengths.append(pad_len)
    #         batched_input_ids.append(ids)
    #         batched_attention_mask.append(mask)
    #         batched_pixel_values.append(inp["pixel_values"])
    #         batched_image_grid_thw.append(inp["image_grid_thw"])
    #         if inp["pixel_values"] is not None:
    #             # Estimate number of images from pixel_values or image_grid_thw
    #             if inp["image_grid_thw"] is not None:
    #                 batched_num_images.append(inp["image_grid_thw"].size(0))
    #             else:
    #                 batched_num_images.append(1)  # Fallback
    #         else:
    #             batched_num_images.append(0)
        
    #     input_ids = torch.stack(batched_input_ids)
    #     attention_mask = torch.stack(batched_attention_mask)
        
    #     # Handle pixel_values and image_grid_thw if present
    #     pixel_values = None
    #     image_grid_thw = None

    #     if any(pv is not None for pv in batched_pixel_values):
    #         # Collect non-None pixel_values
    #         valid_pixel_values = [pv for pv in batched_pixel_values if pv is not None]
    #         if len(valid_pixel_values) > 0:
    #             pixel_values = torch.cat(valid_pixel_values, dim=0)
    #             valid_image_grid_thw = [ig for ig in batched_image_grid_thw if ig is not None]
    #             if len(valid_image_grid_thw) > 0:
    #                 image_grid_thw = torch.cat(valid_image_grid_thw, dim=0)

        
    #     import pdb; pdb.set_trace()
    #     # Step 3: Forward through model
    #     model_inputs = {"input_ids": input_ids.to(device), "attention_mask": attention_mask.to(device)}
    #     if pixel_values is not None:
    #         if image_grid_thw is not None:
    #             model_inputs["pixel_values"] = pixel_values.to(device)
    #             model_inputs["image_grid_thw"] = image_grid_thw.to(device)
    #         else:
    #             model_inputs["pixel_values"] = pixel_values.to(device)
    #     if "logits_to_keep" in self.model_kwarg_keys:
    #         max_completion_len = max(len(comp_ids) for comp_ids in completion_ids_list if comp_ids)
    #         model_inputs["logits_to_keep"] = max_completion_len + 1 if max_completion_len > 0 else 1
        
    #     model_inputs["use_cache"] = False
        
    #     with torch.no_grad():
    #         logits = model(**model_inputs).logits
        
    #     # Step 4: Compute logps for completion tokens
    #     logits = logits[:, :-1, :]  # (B, L-1, H)
        
    #     all_logps = []
    #     for i in range(batch_size):
    #         prompt_len = prompt_lengths[i]
    #         comp_ids = completion_ids_list[i]
    #         pad_len = padding_lengths[i]
            
    #         if len(comp_ids) == 0:
    #             all_logps.append(torch.tensor([], device=device))
    #             continue
            
    #         # Extract logits for completion tokens
    #         # Account for left padding: actual prompt position = pad_len + prompt_len
    #         actual_prompt_start = pad_len + prompt_len - 1
    #         comp_logits = logits[i, actual_prompt_start:actual_prompt_start + len(comp_ids), :]  # (T, V)
            
    #         # Divide by temperature
    #         comp_logits = comp_logits / self.temperature
            
    #         # Compute logps using selective_log_softmax
    #         comp_ids_tensor = torch.tensor(comp_ids, device=device)
    #         comp_logps = selective_log_softmax(comp_logits, comp_ids_tensor.unsqueeze(0)).squeeze(0)  # (T,)
            
    #         # Set image token logps to 0
    #         img_positions = image_token_positions_list[i]
    #         if img_positions:
    #             comp_logps[img_positions] = 0.0
            
    #         all_logps.append(comp_logps)
        
    #     # Step 5: Pad to same length
    #     max_comp_len = max(len(lp) for lp in all_logps) if all_logps else 0
    #     if max_comp_len > 0:
    #         padded_logps = []
    #         for lp in all_logps:
    #             pad_len = max_comp_len - lp.size(0)
    #             if pad_len > 0:
    #                 lp = torch.cat([lp, torch.zeros(pad_len, device=device)])
    #             padded_logps.append(lp)
    #         return torch.stack(padded_logps)
    #     else:
    #         return torch.zeros(batch_size, 0, device=device)

    def get_logps_new(self, model, messages):
        """
        计算 messages 中 assistant 部分每个 token 的 logp。
        自动 mask 掉 user prompt 部分以及所有的 image tokens。
        """
        device = self.accelerator.device
        batch_size = len(messages)
        
        # 1. 准备数据列表
        all_input_ids = []
        all_attention_mask = []
        all_pixel_values = []
        all_image_grid_thw = []
        
        # 用于记录有效 logps 的 mask (1 for valid assistant text, 0 for others)
        all_loss_mask = [] 

        # Qwen2-VL 的特殊 image token IDs
        # 151652: <|vision_start|>
        # 151653: <|vision_end|>
        # 151655: <|image_pad|> (这是主要的图片占位符)
        image_token_ids = {151652, 151653, 151655}

        for i, msg in enumerate(messages):
            # A. 编码 User 部分 (用于确定 Prompt 长度)
            # msg[0] 是 User, msg[1:] 是 Assistant (包含 interleaved images)
            
            user_only_msg = [msg[0]] 
            
            # 使用 apply_chat_template 生成 user 的 text (不做 tokenize，只生成 prompt 字符串)
            # 注意：这里我们让 processor 处理图片，得到 prompt 部分的长度
            user_enc = self.processing_class.apply_chat_template(
                conversation=user_only_msg,
                add_generation_prompt=True, # 添加 <|im_start|>assistant
                tokenize=True,
                return_dict=True,
                return_tensors="pt",
                **self.chat_template_kwargs,
            )
            prompt_len = user_enc["input_ids"].shape[1]

            # B. 编码 Full Message (User + Assistant)
            full_enc = self.processing_class.apply_chat_template(
                conversation=msg,
                add_generation_prompt=False,
                tokenize=True,
                return_dict=True,
                return_tensors="pt",
                **self.chat_template_kwargs,
            )
            
            ids = full_enc["input_ids"][0] # (L,)
            mask = full_enc["attention_mask"][0] # (L,)
            
            # C. 构建 Loss Mask
            # 初始全 0
            loss_mask = torch.zeros_like(ids, dtype=torch.float32)
            
            # 1. 设置 Assistant 部分为 1 (从 prompt_len 开始)
            if len(ids) > prompt_len:
                loss_mask[prompt_len:] = 1.0
            
            # 2. Mask 掉 Image Tokens
            # 遍历 ids，如果是 image token，则 mask 设为 0
            # 使用 tensor 操作加速
            is_image_token = torch.isin(ids, torch.tensor(list(image_token_ids), device=ids.device))
            loss_mask[is_image_token] = 0.0

            # 3. Mask 掉 Padding (如果 attention mask 里面有 padding)
            loss_mask = loss_mask * mask.float()

            # 收集数据
            all_input_ids.append(ids)
            all_attention_mask.append(mask)
            all_loss_mask.append(loss_mask)
            
            if "pixel_values" in full_enc:
                all_pixel_values.append(full_enc["pixel_values"])
            if "image_grid_thw" in full_enc:
                all_image_grid_thw.append(full_enc["image_grid_thw"])

        # 2. Batch Padding (Left Padding for consistency with inference, though Right Padding is fine for pure forwarding)
        # 为了计算方便，这里我们使用 Right Padding，方便对齐 logits 和 labels
        max_len = max(len(ids) for ids in all_input_ids)
        
        batched_input_ids = []
        batched_attention_mask = []
        batched_loss_mask = []

        for ids, mask, loss_m in zip(all_input_ids, all_attention_mask, all_loss_mask):
            pad_len = max_len - len(ids)
            if pad_len > 0:
                # Right Padding
                ids = torch.cat([ids, torch.full((pad_len,), self.pad_token_id, dtype=ids.dtype, device=ids.device)])
                mask = torch.cat([mask, torch.zeros((pad_len,), dtype=mask.dtype, device=mask.device)])
                loss_m = torch.cat([loss_m, torch.zeros((pad_len,), dtype=loss_m.dtype, device=loss_m.device)])
            
            batched_input_ids.append(ids)
            batched_attention_mask.append(mask)
            batched_loss_mask.append(loss_m)

        input_ids = torch.stack(batched_input_ids).to(device)
        attention_mask = torch.stack(batched_attention_mask).to(device)
        final_loss_mask = torch.stack(batched_loss_mask).to(device) # (B, L)

        # 3. 处理 Vision Inputs (Concatenate)
        model_inputs = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "use_cache": False
        }

        if len(all_pixel_values) > 0:
            model_inputs["pixel_values"] = torch.cat(all_pixel_values, dim=0).to(device)
            model_inputs["image_grid_thw"] = torch.cat(all_image_grid_thw, dim=0).to(device)

        # 4. Model Forward
        with torch.no_grad():
            outputs = model(**model_inputs)
            logits = outputs.logits # (B, L, V)

        # 5. 计算 Logprobs
        # Shift logits and labels
        # logits 预测下一个 token，所以 logits[:, :-1] 预测 input_ids[:, 1:]
        shift_logits = logits[:, :-1, :]
        shift_labels = input_ids[:, 1:]
        shift_loss_mask = final_loss_mask[:, 1:]

        # 计算 CrossEntropy (reduction='none' to keep shape (B, L-1))
        # log_softmax(logits).gather(labels) 
        # 为了节省显存，不直接存 log_softmax 的大 tensor
        
        # log_probs shape: (B, L-1)
        shift_log_probs = selective_log_softmax(shift_logits, shift_labels) 

        # 6. Apply Mask
        # 只保留 assistant 文本部分的 logps，其他设为 0
        final_log_probs = shift_log_probs * shift_loss_mask

        # 7. Restore Shape (Optional)
        # 如果需要和原始 input_ids 长度一致，可以 pad 一个 0 在最后或最前
        # 这里直接返回 masked logprobs，通常 GRPO 需要的是有效 token 的 sum 或 mean
        # 为了保持 (B, L-1) 结构，这里直接返回
        
        # 注意：这里如果为了和外部 batch size 对齐，可能需要 pad 回 (B, L) 或者根据需求处理
        # GRPO 通常需要每个 token 的 logp 用于计算 KL 和 Advantage
        
        # 为了方便，我们在最后补一列 0，使其形状变为 (B, L)，与输入对齐（虽然最后一个 token 没有预测）
        padding = torch.zeros((batch_size, 1), device=device)
        final_log_probs_padded = torch.cat([final_log_probs, padding], dim=1)

        return final_log_probs_padded

    def _compute_vlm_rewards(
        self,
        questions: list[str],
        completions_text: list[str],
        completion_contents: list[list[dict]],
        solutions: Optional[list[Any]] = None,
    ) -> torch.Tensor:
        """
        使用 Qwen2.5-VL reward 模型计算每个样本的标量 reward。

        策略：每个 rank 独立计算自己 batch 的 reward（并行，互不等待）。
        在 reward_infer 之前先让 vLLM sleep(level=1) 释放 GPU 显存（offload 权重到 CPU），
        完成后 wake_up 恢复。这样 RM generate 有充足显存，且不依赖任何跨 rank 通信。
        """
        import re
        device = self.accelerator.device
        rank = self.accelerator.process_index
        n = len(completions_text)
        should_debug = (
            self.accelerator.is_main_process
            and getattr(self.args, "debug_rollout_print_samples", 0) > 0
            and (self.state.global_step % max(1, getattr(self.args, "debug_rollout_print_every", 50)) == 0)
        )

        # -------- 构造 judge prompt --------
        sols = solutions if solutions is not None else ["" for _ in range(n)]
        reward_messages_batch: list[list[dict]] = []
        for question, comp_str, solution_text in zip(questions, completions_text, sols):
            solution_text = re.sub(r"<\|code_start\|>.*?<\|code_end\|>", "", solution_text or "", flags=re.DOTALL)
            judge_prompt = build_judge_prompt(solution_text, comp_str)
            reward_messages_batch.append([{"role": "user", "content": [{"type": "text", "text": judge_prompt}]}])

        # -------- 每个 rank 独立运行 RM inference，用完立即释放显存 --------
        # 策略：每次 reward_infer 临时加载 RM 到 GPU，用完立刻 del + empty_cache，
        # 确保进入 ZeRO-3 训练前 RM 的 16GB 完全释放。
        # 使用 self.reward_model 作为"已加载的引用"，但每次都重新 move to GPU，用完 move back。
        # 实际上对于 4bit bnb 模型，最简单的方式是每次 load，用完 del。

        # ---- 同步所有 rank，确保同时进入 RM 加载，避免 ZeRO-3 NCCL 序列错位 ----
        # 这是关键：reward_infer 完成时间各 rank 不同，必须在加载 RM 前同步一次，
        # 否则快的 rank 在慢的 rank 还在 reward_infer 时就开始加载 RM，
        # RM 加载内部可能触发 NCCL 操作，导致序列号偏移。
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            torch.distributed.barrier()

        _t_rm = time.time()

        # 每次临时加载 RM 到 GPU，用完立刻 del（4bit bnb 不支持 .to("cpu")）
        from transformers import Qwen2_5_VLForConditionalGeneration
        import transformers.integrations.deepspeed as _hf_ds_integ
        _saved_ref = _hf_ds_integ._hf_deepspeed_config_weak_ref
        _hf_ds_integ._hf_deepspeed_config_weak_ref = None
        try:
            reward_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                self.reward_model_name_or_path, torch_dtype="auto", device_map={"": device},
            )
        finally:
            _hf_ds_integ._hf_deepspeed_config_weak_ref = _saved_ref
        reward_model.eval()
        for p in reward_model.parameters():
            p.requires_grad_(False)

        try:
            out_texts = reward_infer(
                reward_model,
                self.reward_processor,
                reward_messages_batch,
                max_new_tokens=512,
                debug_print=getattr(self.args, "debug_rollout_print_samples", 0) if should_debug else 0,
            )
        except Exception as _e:
            print(f"[reward_infer] rank={rank} ERROR: {_e}")
            out_texts = ["" for _ in range(n)]

        rewards_list: list[float] = []
        for t in out_texts:
            tt = (t or "").strip()
            rewards_list.append(1.0 if '"correct"' in tt and "1" in tt else 0.0)

        _dt_rm = time.time() - _t_rm
        print(f"[reward_infer] rank={rank} batch={n} time={_dt_rm:.1f}s")

        if should_debug:
            k = min(getattr(self.args, "debug_rollout_print_samples", 0), n)
            print(f"[reward_parse] step={self.state.global_step} showing={k}")
            for i in range(k):
                jp = (reward_messages_batch[i][0]["content"][0].get("text", "") or "")[:300].replace("\n", "\\n")
                ot = ((out_texts[i] if i < len(out_texts) else "") or "")[:200].replace("\n", "\\n")
                print(f"[reward_parse][{i}] judge={jp}")
                print(f"[reward_parse][{i}] out={ot} -> reward={rewards_list[i]}")

        rewards_tensor = torch.tensor(rewards_list, device=device, dtype=torch.float32)

        # -------- 关键：彻底释放 RM 的 GPU 显存，给 ZeRO-3 训练腾位置 --------
        del reward_model
        # 清理所有中间 tensor（KV cache、激活值等）
        torch.cuda.empty_cache()
        # 同步 CUDA stream
        torch.cuda.synchronize()
        print(f"[reward_infer] rank={rank} GPU cleared, ready for training")

        # ---- 再次同步，确保所有 rank 都完成 RM 释放，同时进入训练 ----
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            torch.distributed.barrier()

        # vLLM 保持 sleep 状态，下一轮 _move_model_to_vllm 会自动 wake_up。
        return rewards_tensor

    @profiling_decorator
    def _generate_and_score_completions(
        self, inputs: list[dict[str, Union[torch.Tensor, Any]]]
    ) -> dict[str, Union[torch.Tensor, Any]]:
        
        device = self.accelerator.device
        # 注意：inputs 里的 "images" 只包含「用户原始图片」，不会包含生成过程中追加的图片，
        # 真正送进编码器 / 模型的图片数量要以后面 messages 中所有 image segment 为准，
        # 因此这里先不依赖 inputs["images"] 来确定 num_images。
        # 数据集中我们约定：images 字段可以是 None（无图）或者 PIL.Image 列表。
        # 这里统一把 None 当作 0 张图片处理，避免对 None 调用 len()。
        input_num_images = []
        for x in inputs:
            imgs = x.get("images", None)
            if imgs is None:
                input_num_images.append(0)
            else:
                input_num_images.append(len(imgs))
        
        # ------------------------------------------------------------------
        # 1. 准备生成用的 Prompt
        #    将原始的 prompt 统一转换为「纯文本问题字符串」
        #    然后按 Qwen-VL 的多模态格式重新组装 messages
        # ------------------------------------------------------------------
        def _extract_question_from_prompt(prompt_obj):
            # 1) 已经是纯字符串
            if isinstance(prompt_obj, str):
                return prompt_obj

            # 2) 是对话列表：[{role: "...", content: ...}, ...]
            if isinstance(prompt_obj, list) and prompt_obj:
                first_turn = prompt_obj[0]
                content = first_turn.get("content", None)

                # 2a) content 是单个 dict（我们在 make_conversation 里就是这样构造的）
                #     {"type": "text", "text": example["problem"]}
                if isinstance(content, dict):
                    return content.get("text", "")

                # 2b) content 是 list（标准 Qwen-VL chat：[{type: "image"/"text", ...}, ...]）
                if isinstance(content, list):
                    for seg in content:
                        if isinstance(seg, dict) and seg.get("type") == "text":
                            return seg.get("text", "")

            # 3) 兜底：转成字符串，至少不报错
            return str(prompt_obj)

        # Some datasets/collators may provide each sample as a plain prompt object (e.g. list[dict] conversation)
        # instead of a dict with a "prompt" key. Be defensive here to avoid hard-crashes.
        def _get_field(sample, key, default=None):
            if isinstance(sample, dict):
                return sample.get(key, default)
            return default

        prompt_objs = []
        for sample in inputs:
            if isinstance(sample, dict) and "prompt" in sample:
                prompt_objs.append(sample["prompt"])
            else:
                prompt_objs.append(sample)

        prompts_text = [_extract_question_from_prompt(p) for p in prompt_objs]
        images_batch = [_get_field(x, "images", []) for x in inputs]
        # 允许从 dataset 透传标准答案/标签（例如 examples/scripts/grpo_vlm.py 里加的 solution 字段）
        solutions = [_get_field(x, "solution", None) for x in inputs]

        formatted_prompts = []
        for i, question_text in enumerate(prompts_text):
            message = [{"role": "user", "content": []}]
            # 先追加图片
            if images_batch[i]:
                for img in images_batch[i]:
                    message[0]["content"].append({"type": "image", "image": img})
            # 再追加「纯文本问题」
            message[0]["content"].append({"type": "text", "text": question_text})
            formatted_prompts.append(message)

        # ------------------------------------------------------------------
        # 2. 生成 (Rollout) - 不带梯度，仅为了获取“轨迹”
        # ------------------------------------------------------------------
        with torch.no_grad():
            # messages 包含了完整的 User + Assistant (Thought+Code+Image+Output)
            messages = self._generate(formatted_prompts)

        # colocate 模式：各 rank 独立做 vLLM 生成，生成速度不同，需要同步。
        # 注意：每个 rank 独立执行 reward_infer，无需跨 rank 同步

        # ------------------------------------------------------------------
        # 3. 提取纯文本用于 Reward 计算
        # ------------------------------------------------------------------
        # 同时构造：
        # - completions_text: 仅用于基于字符串的 reward
        # - completion_contents: 完整的多模态输出（含图片），方便 VLM Reward 使用
        completions_text = []
        completion_contents = []
        for msg in messages:
            assistant_content = msg[-1]["content"]
            completion_contents.append(assistant_content)

            full_text = ""
            for item in assistant_content:
                if item["type"] == "text":
                    full_text += item["text"]
                import re
                # 删除 <|code_start|> 和 <|code_end|> 之间的内容
                def remove_code_blocks(text: str) -> str:
                    # 非贪婪匹配 <|code_start|> 和 <|code_end|> 之间的任意内容（跨行）
                    remove1 = re.sub(r"<\|code_start\|>.*?<\|code_end\|>", "", text, flags=re.DOTALL)
                    remove2 = re.sub(r"import matplotlib.pyplot.*?<\|code_end\|>", "", remove1, flags=re.DOTALL)
                    return remove2
                full_text = remove_code_blocks(full_text)
                # elif item["type"] == "image":
                #     # 用与 Qwen-VL chat template 一致的视觉占位符，保证序列结构不丢失
                #     full_text += "<|vision_start|><|image_pad|><|vision_end|>"
                
            completions_text.append(full_text)

        rewards = self._compute_vlm_rewards(
            questions=formatted_prompts,
            completions_text=completions_text,
            completion_contents=completion_contents,
            solutions=solutions,
        )

        # colocate 模式：各 rank 独立做 reward inference，速度不同。
        # 在进入 ZeRO-3 参数 gather 之前必须同步，否则快的 rank 会超时等待慢的 rank。
        # 注意：每个 rank 独立执行 reward_infer，无需跨 rank 同步

        reshaped_rewards = rewards.view(-1, self.num_generations)
        mean_rewards = reshaped_rewards.mean(dim=1, keepdim=True)
        std_rewards = reshaped_rewards.std(dim=1, keepdim=True)
        advantages = (reshaped_rewards - mean_rewards) / (std_rewards + 1e-4)
        advantages = advantages.flatten()

        # ------------------------------------------------------------------
        # 5. 【关键步骤】准备 Training Forward 需要的 Tensors
        #    这里不计算 logps，而是把数据整理好，交给 compute_loss 去算带梯度的 logps
        # ------------------------------------------------------------------
        
        # 这里的逻辑其实就是把 get_logps_new 的前半部分（Tokenization）搬过来了
        # 目的是产生 input_ids, masks, pixel_values
        
        all_prompt_ids = []
        all_prompt_masks = []
        all_completion_ids = []
        all_completion_masks = [] # 这个 mask 很重要，用于指示哪些是 assistant text (需要算 loss)
        all_completion_attn_masks = []  # attention mask：assistant 全部 token（含图片 token）都应为 1
        all_pixel_values = []
        all_image_grid_thw = []
        num_images = []  # 必须与 processor 实际编码的图片数一致，否则 Qwen2.5-VL get_rope_index 会报 151655 not in list

        # 特殊 token 定义 (Qwen2-VL)
        image_token_ids = {151652, 151653, 151655} 

        from qwen_vl_utils import process_vision_info

        # 预计算 generation prompt ("<|im_start|>assistant\n") 的 token 数，
        # 用于在 full_ids 中通过搜索最后一个 <|im_start|> 来定位 assistant 内容起点。
        im_start_token_id = self.processing_class.tokenizer.convert_tokens_to_ids("<|im_start|>")
        _dummy = [{"role": "user", "content": "x"}]
        _with_gen = self.processing_class.tokenizer.apply_chat_template(
            _dummy, add_generation_prompt=True, tokenize=True
        )
        _without_gen = self.processing_class.tokenizer.apply_chat_template(
            _dummy, add_generation_prompt=False, tokenize=True
        )
        gen_prompt_token_count = len(_with_gen) - len(_without_gen)

        _tok_t0 = time.time()
        for i, msg in enumerate(messages):
            # 只编码一次完整序列（传入真实图片），避免对每条消息重复调用 process_vision_info
            full_text = self.processing_class.apply_chat_template(
                conversation=msg, add_generation_prompt=False, tokenize=False, **self.chat_template_kwargs
            )
            f_img, f_vid = process_vision_info([msg])
            full_enc = self.processing_class(
                text=[full_text], images=f_img, videos=f_vid, padding=False, return_tensors="pt"
            )
            del f_img, f_vid

            f_ids = full_enc["input_ids"][0]

            # 通过搜索最后一个 <|im_start|>（即 assistant turn 起始）来确定 prompt 长度，
            # 再加上 gen_prompt_token_count 跳过 "<|im_start|>assistant\n" 本身
            im_start_positions = (f_ids == im_start_token_id).nonzero(as_tuple=True)[0]
            p_len = im_start_positions[-1].item() + gen_prompt_token_count

            n_img_from_grid = full_enc["image_grid_thw"].shape[0] if "image_grid_thw" in full_enc else 0
            count_151655 = (f_ids == 151655).sum().item()
            n_img_use = min(n_img_from_grid, count_151655) if n_img_from_grid else 0
            num_images.append(n_img_use)
            
            
            # C. 构建 Completion Mask (Loss Mask)
            # 逻辑：只有 Assistant 的 Text 部分为 1，User 部分和 Image Token 部分为 0
            c_mask = torch.zeros_like(f_ids[p_len:], dtype=torch.long)
            
            # 标记 Assistant 部分为 1
            c_mask[:] = 1 
            
            # 再次把 Image Token 挖掉 (设为 0)
            # 注意 f_ids[p_len:] 是 assistant 部分的 ids
            assistant_ids = f_ids[p_len:]
            is_img = torch.isin(assistant_ids, torch.tensor(list(image_token_ids), device=assistant_ids.device))
            c_mask[is_img] = 0

            # 收集
            all_prompt_ids.append(f_ids[:p_len])
            all_prompt_masks.append(torch.ones(p_len, dtype=torch.long))
            all_completion_ids.append(assistant_ids)
            all_completion_masks.append(c_mask) # 这是真正用于计算 loss 的 mask
            all_completion_attn_masks.append(torch.ones_like(assistant_ids, dtype=torch.long))
            
            if n_img_use > 0:
                # 只传入前 n_img_use 张图，与 input_ids 中 151655 个数一致，避免 get_rope_index 报错。
                # 注意：这里保持 encoder 返回的 device，不手动造空 tensor，避免 cpu / cuda 混合。
                thw = full_enc["image_grid_thw"]
                rows_per_img = thw.prod(dim=-1)
                row_end = rows_per_img[:n_img_use].sum().item()
                all_pixel_values.append(full_enc["pixel_values"][:row_end])
                all_image_grid_thw.append(thw[:n_img_use])

        _tok_dt = time.time() - _tok_t0
        print(f"{_debug_rank_device_prefix()} tokenization_loop time={_tok_dt:.1f}s msgs={len(messages)}")

        # D. Batch Padding
        prompt_ids = pad(all_prompt_ids, padding_value=self.pad_token_id, padding_side="left")
        prompt_mask = pad(all_prompt_masks, padding_value=0, padding_side="left")
        completion_ids = pad(all_completion_ids, padding_value=self.pad_token_id, padding_side="right")
        completion_mask = pad(all_completion_masks, padding_value=0, padding_side="right") # Padding 部分 mask 也是 0
        completion_attn_mask = pad(all_completion_attn_masks, padding_value=0, padding_side="right")

        pixel_values = torch.cat(all_pixel_values, dim=0) if all_pixel_values else None
        image_grid_thw = torch.cat(all_image_grid_thw, dim=0) if all_image_grid_thw else None

        # ------------------------------------------------------------------
        # 6. 返回
        # ------------------------------------------------------------------
        return {
            "prompt_ids": prompt_ids.to(device),
            "prompt_mask": prompt_mask.to(device),
            "completion_ids": completion_ids.to(device),
            # 这是 loss mask（assistant 文本=1，图片 token=0，padding=0）
            "completion_mask": completion_mask.to(device),
            # 这是 attention mask（assistant 全 token=1，padding=0），用于模型前向，避免把图片 token mask 掉
            "completion_attn_mask": completion_attn_mask.to(device),
            "pixel_values": pixel_values.to(device) if pixel_values is not None else None,
            "image_grid_thw": image_grid_thw.to(device) if image_grid_thw is not None else None,
            "num_images": num_images,
            
            "advantages": advantages.to(device),
            "rewards": rewards,

            "completions": completions_text,
            "completion_contents": completion_contents,
            "prompts": prompts_text,
        }

    def _generate_and_score_completions_old(
        self, inputs: list[dict[str, Union[torch.Tensor, Any]]]
    ) -> dict[str, Union[torch.Tensor, Any]]:
        device = self.accelerator.device
        mode = "train" if self.model.training else "eval"

        # inputs: {'image': <PIL.Image.Image>, 'prompt': '', 'solution': ''}
        # import pdb; pdb.set_trace()

        prompts = [x["prompt"] for x in inputs]

        if "images" in inputs[0]:
            images = [example.get("images") for example in inputs]
        # Transformers requires at least one image in the batch, otherwise it throws an error
        if images is not None and all(img_list == [] for img_list in images):
            images = None

        # images = [[<PIL.Image.Image>], [<PIL.Image.Image>], ...]

        # If the prompts are conversational and the inputs contain images, we need to convert the prompts from
        # [{"role": "user", "content": "What color is the sky?"}] to
        # [{"role": "user", "content": [{"type": "image", "image": <Image>}, {"type": "text", "text": "What color is the sky?"}]}]
        # if images is not None:
            # prompts = [prepare_multimodal_messages(prompt, image_list) for prompt, image_list in zip(prompts, images)]
        for i, prompt in enumerate(prompts):
            message = [{"role": "user", "content": []}]
            for j in range(len(images[i])):
                message[0]["content"].append({"type": "image", "image": images[i][j]})
            message[0]["content"].append({"type": "text", "text": prompts[i][0]["content"]["text"]})
            prompts[i] = message

        # prompt_ids_list, completion_ids_list, num_items_in_batch, sampling_per_token_logps_list, extra_fields = (
        #     self._generate(prompts)
        # )

        # # Convert lists of token IDs to padded tensors
        # prompt_ids = [torch.tensor(ids, device=device) for ids in prompt_ids_list]
        # prompt_mask = [torch.ones_like(ids, dtype=torch.long) for ids in prompt_ids]
        # prompt_ids = pad(prompt_ids, padding_value=self.pad_token_id, padding_side="left")
        # prompt_mask = pad(prompt_mask, padding_value=0, padding_side="left")
        # completion_ids = [torch.tensor(ids, device=device) for ids in completion_ids_list]
        # completion_mask = [torch.ones_like(ids, dtype=torch.long) for ids in completion_ids]
        # completion_ids = pad(completion_ids, padding_value=self.pad_token_id, padding_side="right")
        # completion_mask = pad(completion_mask, padding_value=0, padding_side="right")
        # if sampling_per_token_logps_list is not None:
        #     sampling_per_token_logps = [torch.tensor(logps, device=device) for logps in sampling_per_token_logps_list]
        #     sampling_per_token_logps = pad(sampling_per_token_logps, padding_value=0.0, padding_side="right")
        # else:
        #     sampling_per_token_logps = None

        # # If mask_truncated_completions is enabled, zero out truncated completions in completion_mask
        # if self.mask_truncated_completions:
        #     eos_and_pad = [self.eos_token_id, self.pad_token_id]
        #     is_truncated = torch.tensor([ids[-1] not in eos_and_pad for ids in completion_ids_list], device=device)
        #     completion_mask = completion_mask * (~is_truncated).unsqueeze(1).int()

        # # Mask out image token positions in completion_mask (ignore image logprobs)
        # if extra_fields and "image_token_positions" in extra_fields:
        #     image_token_positions = extra_fields["image_token_positions"]
        #     for i, img_positions in enumerate(image_token_positions):
        #         if img_positions and i < completion_mask.size(0):
        #             for pos in img_positions:
        #                 if pos < completion_mask.size(1):
        #                     completion_mask[i, pos] = 0

        # # Concatenate prompt_mask with completion_mask for logit computation
        # prompt_completion_ids = torch.cat([prompt_ids, completion_ids], dim=1)  # (B, P+C)
        # attention_mask = torch.cat([prompt_mask, completion_mask], dim=1)  # (B, P+C)

        # logits_to_keep = completion_ids.size(1)  # we only need to compute the logits for the completion tokens
        # batch_size = self.args.per_device_train_batch_size if mode == "train" else self.args.per_device_eval_batch_size

        # num_images = [len(img_list) for img_list in images] if images is not None else None

        # # Get forward_kwargs for models with multimodal inputs
        # if images is not None:
        #     prompts_text = [
        #         apply_chat_template({"prompt": prompt}, self.processing_class, **self.chat_template_kwargs)["prompt"]
        #         for prompt in prompts
        #     ]
        #     prompt_inputs = self.processing_class(images=images, text=prompts_text, padding=True, return_tensors="pt")
        #     prompt_inputs = super()._prepare_inputs(prompt_inputs)
        #     forward_kwargs = {k: v for k, v in prompt_inputs.items() if k not in ["input_ids", "attention_mask"]}
        # else:
        #     forward_kwargs = {}

        # # If token_type_ids are used, extend them with zeros for the completion part
        # if "token_type_ids" in forward_kwargs:
        #     token_type_ids = forward_kwargs["token_type_ids"]
        #     forward_kwargs["token_type_ids"] = torch.cat(
        #         [token_type_ids, token_type_ids.new_zeros(completion_ids.shape)], dim=1
        #     )

        messages = self._generate(prompts)
        # 此处不再预先计算 logps，统一在训练阶段的 _compute_loss 中，
        # 直接对当前模型在生成序列上的文字 token 计算 logprobs。
        # prompts_text = self.processing_class.batch_decode(prompt_ids, skip_special_tokens=True)
        # completions_text = self.processing_class.batch_decode(completion_ids, skip_special_tokens=True)
        # if is_conversational(inputs[0]):
        #     completions = []
        #     for prompt, completion in zip(prompts, completions_text):
        #         bootstrap = prompt.pop()["content"] if prompt[-1]["role"] == "assistant" else ""
        #         completions.append([{"role": "assistant", "content": bootstrap + completion}])
        # else:
        #     completions = completions_text

        # # Merge extra_fields from rollout_func into inputs for reward functions
        # if extra_fields:
        #     for i, inp in enumerate(inputs):
        #         for key, values in extra_fields.items():
        #             if isinstance(values, list) and i < len(values):
        #                 inp[key] = values[i]
        #             elif not isinstance(values, list):
        #                 inp[key] = values

        # Calculate rewards for each reward function. rewards_per_func aggregates rewards across all processes. This is
        # important because rewards will be normalized per group, and completions are distributed. We will later slice
        # rewards_per_func to extract each process's subset.
        # rewards_per_func = self._calculate_rewards(inputs, prompts, completions, completion_ids_list)

        # # Apply weights to each reward function's output and sum
        # rewards = (rewards_per_func * self.reward_weights.to(device).unsqueeze(0)).nansum(dim=1)

        # # Compute grouped-wise rewards
        # mean_grouped_rewards = rewards.view(-1, self.num_generations).mean(dim=1)

        # # Normalize the rewards to compute the advantages
        # mean_grouped_rewards = mean_grouped_rewards.repeat_interleave(self.num_generations, dim=0)
        # advantages = rewards - mean_grouped_rewards

        # if self.scale_rewards in ["group", "none"]:
        #     # If self.scale_rewards = "none", we'll still log group level std
        #     std_rewards = rewards.view(-1, self.num_generations).std(dim=1)
        #     std_rewards = std_rewards.repeat_interleave(self.num_generations, dim=0)
        # elif self.scale_rewards == "batch":
        #     # Compute global std
        #     std_rewards = rewards.std().expand_as(rewards)
        # else:
        #     raise ValueError(
        #         f"Invalid value for scale_rewards: {self.scale_rewards}. Must be one of 'batch', 'group', or 'none'."
        #     )

        # is_std_zero = torch.isclose(std_rewards, torch.zeros_like(std_rewards))
        # if self.scale_rewards != "none":
        #     advantages = advantages / (std_rewards + 1e-4)

        # # Slice to keep only the local part of the data
        # process_slice = slice(
        #     self.accelerator.process_index * len(prompts),
        #     (self.accelerator.process_index + 1) * len(prompts),
        # )
        # all_process_advantages = advantages.clone()  # keep the aggregated advantages for logging
        # advantages = advantages[process_slice]

        # # Calculate mean reward per function, but only for samples where the function was applied (non-NaN values)
        # for i, reward_func_name in enumerate(self.reward_func_names):
        #     mean_rewards = torch.nanmean(rewards_per_func[:, i]).item()
        #     self._metrics[mode][f"rewards/{reward_func_name}/mean"].append(mean_rewards)
        #     std_func_rewards = nanstd(rewards_per_func[:, i]).item()
        #     self._metrics[mode][f"rewards/{reward_func_name}/std"].append(std_func_rewards)
        # self._metrics[mode]["reward"].append(mean_grouped_rewards.mean().item())
        # self._metrics[mode]["reward_std"].append(std_rewards.mean().item())
        # self._metrics[mode]["frac_reward_zero_std"].append(is_std_zero.float().mean().item())

        # # Log prompt and completion texts
        # self._logs["prompt"].extend(gather_object(prompts_text))
        # self._logs["completion"].extend(gather_object(completions_text))
        # for i, name in enumerate(self.reward_func_names):
        #     self._logs["rewards"][name].extend(rewards_per_func[:, i].tolist())
        # self._logs["advantages"].extend(all_process_advantages.tolist())

        # if images is not None:
        #     self._logs["images"].extend(gather_object(images))

        # if self.use_vllm and self.vllm_importance_sampling_correction:
        #     delta = torch.abs(old_per_token_logps - sampling_per_token_logps)
        #     delta = delta[completion_mask.bool()]
        #     mean_delta = torch.mean(delta) if delta.numel() > 0 else torch.tensor(0.0, device=device)
        #     max_delta = torch.max(delta) if delta.numel() > 0 else torch.tensor(0.0, device=device)
        #     self._metrics[mode]["sampling/sampling_logp_difference/mean"].append(
        #         self.accelerator.gather(mean_delta).mean().item()
        #     )
        #     self._metrics[mode]["sampling/sampling_logp_difference/max"].append(
        #         self.accelerator.gather(max_delta).max().item()
        #     )

        #     flat_is_ratio = importance_sampling_ratio[completion_mask.bool()]
        #     min_importance_sampling_ratio = (
        #         torch.min(flat_is_ratio) if flat_is_ratio.numel() > 0 else torch.tensor(0.0, device=device)
        #     )
        #     mean_importance_sampling_ratio = (
        #         torch.mean(flat_is_ratio) if flat_is_ratio.numel() > 0 else torch.tensor(0.0, device=device)
        #     )
        #     max_importance_sampling_ratio = (
        #         torch.max(flat_is_ratio) if flat_is_ratio.numel() > 0 else torch.tensor(0.0, device=device)
        #     )
        #     self._metrics[mode]["sampling/importance_sampling_ratio/min"].append(
        #         nanmin(self.accelerator.gather(min_importance_sampling_ratio)).item()
        #     )
        #     self._metrics[mode]["sampling/importance_sampling_ratio/mean"].append(
        #         self.accelerator.gather(mean_importance_sampling_ratio).nanmean().item()
        #     )
        #     self._metrics[mode]["sampling/importance_sampling_ratio/max"].append(
        #         nanmax(self.accelerator.gather(max_importance_sampling_ratio)).item()
        #     )

        # output = {
        #     "prompt_ids": prompt_ids,
        #     "prompt_mask": prompt_mask,
        #     "completion_ids": completion_ids,
        #     "completion_mask": completion_mask,
        #     "advantages": advantages,
        #     "num_items_in_batch": num_items_in_batch,
        # }
        # if old_per_token_logps is not None:
        #     output["old_per_token_logps"] = old_per_token_logps
        # if self.use_vllm and self.vllm_importance_sampling_correction:
        #     output["importance_sampling_ratio"] = importance_sampling_ratio
        # if ref_per_token_logps is not None:
        #     output["ref_per_token_logps"] = ref_per_token_logps
        # if "pixel_values" in forward_kwargs:
        #     output["pixel_values"] = forward_kwargs["pixel_values"]
        # if "image_grid_thw" in forward_kwargs:
        #     output["image_grid_thw"] = forward_kwargs["image_grid_thw"]
        # if "pixel_attention_mask" in forward_kwargs:
        #     output["pixel_attention_mask"] = forward_kwargs["pixel_attention_mask"]
        # if "image_sizes" in forward_kwargs:
        #     output["image_sizes"] = forward_kwargs["image_sizes"]
        # if "token_type_ids" in forward_kwargs:
        #     output["token_type_ids"] = forward_kwargs["token_type_ids"]
        # if images is not None:
        #     output["num_images"] = num_images
        # return output

    def compute_liger_loss(self, unwrapped_model, inputs):
        # Compute the per-token log probabilities for the model
        prompt_ids, prompt_mask = inputs["prompt_ids"], inputs["prompt_mask"]
        completion_ids, completion_mask = inputs["completion_ids"], inputs["completion_mask"]
        input_ids = torch.cat([prompt_ids, completion_ids], dim=1)
        attention_mask = torch.cat([prompt_mask, completion_mask], dim=1)
        logits_to_keep = completion_ids.size(1)  # we only need to compute the logits for the completion tokens

        import pdb; pdb.set_trace()

        # Get the last hidden state of the model
        last_hidden_state = self._get_last_hidden_state(
            unwrapped_model,
            input_ids,
            attention_mask,
            logits_to_keep,
            inputs.get("pixel_values"),
            inputs.get("image_grid_thw"),
            inputs.get("pixel_attention_mask"),
            inputs.get("image_sizes"),
        )
        image_token_ids = {151652, 151653, 151655} 
        is_image_token = torch.isin(completion_ids, torch.tensor(list(image_token_ids), device=self.accelerator.device))
        completion_mask = completion_mask.clone()
        completion_mask[is_image_token] = 0

        # compute loss and metrics using liger grpo loss
        loss, metrics = self.liger_grpo_loss(
            _input=last_hidden_state,
            lin_weight=unwrapped_model.lm_head.weight,
            selected_token_ids=completion_ids,
            advantages=inputs["advantages"],
            attention_mask=completion_mask,
            bias=unwrapped_model.lm_head.bias,
            old_per_token_logps=inputs.get("old_per_token_logps"),
            ref_per_token_logps=inputs.get("ref_per_token_logps"),
        )
        # Extract metrics from the liger_grpo_loss output
        # KL divergence is the first metric when beta is non-zero
        mean_kl = metrics[0] if self.beta != 0.0 else None
        clip_ratio = metrics[-1]

        mode = "train" if self.model.training else "eval"
        if self.beta != 0.0:
            self._metrics[mode]["kl"].append(self.accelerator.gather(mean_kl).mean().item())
        self._metrics[mode]["clip_ratio"].append(self.accelerator.gather(clip_ratio).mean().item())
        return loss / self.args.gradient_accumulation_steps

    @profiling_decorator
    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        if return_outputs:
            raise ValueError("The GRPOTrainer does not support returning outputs")
        if self.use_liger_loss:
            # Compute the loss using the liger grpo loss
            unwrapped_model = self.accelerator.unwrap_model(model)
            return self._forward_redirection(model, unwrapped_model, self.compute_liger_loss, unwrapped_model, inputs)
        else:
            return self._compute_loss(model, inputs)

    def _inject_ghost_image_if_needed(self, model, inputs):
        """ZeRO-3 Ghost Dummy Image Hack.

        ZeRO-3 requires every rank to issue the same sequence of AllGather
        collectives.  When a batch is text-only on some ranks but has real
        images on others, the vision encoder (patch_embed etc.) is only
        entered by ranks that have images, causing a collective mismatch and
        an NCCL crash.

        Fix: if *any* rank has pixel_values in this step, every rank without
        them gets a tiny dummy image appended to the padding area of
        completion_ids with attention_mask=0 and completion_mask=0, so the
        visual encoder path is triggered on all ranks but contributes zero
        gradient and zero loss.
        """
        device = self.accelerator.device

        # 1. Check whether this rank has real images
        has_image_local = torch.tensor(
            1 if (inputs.get("pixel_values") is not None and inputs["pixel_values"].numel() > 0) else 0,
            dtype=torch.long, device=device
        )

        # 2. Sync across all ranks: if any rank has an image, global_has_image > 0
        global_has_image = has_image_local.clone()
        torch.distributed.all_reduce(global_has_image, op=torch.distributed.ReduceOp.MAX)

        # 3. If nobody has an image, nothing to do
        if global_has_image.item() == 0:
            return inputs

        # 4. This rank already has images – no patching needed
        if has_image_local.item() == 1:
            return inputs

        # 5. This rank is text-only but other ranks have images: inject ghost image
        model_dtype = next(model.parameters()).dtype if hasattr(model, "parameters") else torch.bfloat16

        # Build dummy encoding once (cached after first call)
        if not hasattr(self, "_ghost_dummy_enc"):
            from PIL import Image as PILImage
            dummy_img = PILImage.new("RGB", (28, 28), color="black")
            msg = [{"role": "user", "content": [{"type": "image", "image": dummy_img}, {"type": "text", "text": ""}]}]
            dummy_prompt = self.processing_class.apply_chat_template(msg, tokenize=False, add_generation_prompt=False)
            self._ghost_dummy_enc = self.processing_class(
                text=[dummy_prompt], images=[dummy_img], return_tensors="pt"
            )

        enc = self._ghost_dummy_enc
        inputs["pixel_values"] = enc["pixel_values"].to(device=device, dtype=model_dtype)
        inputs["image_grid_thw"] = enc["image_grid_thw"].to(device=device)

        # 🚨 [补丁 1] 更新 num_images 数组！告诉底层的 Qwen-VL，我们第0条数据有1张假图
        if "num_images" in inputs:
            batch_size = len(inputs["num_images"])
            inputs["num_images"] = [1] + [0] * (batch_size - 1)

        dummy_ids = enc["input_ids"].to(device)  # (1, pad_len)
        pad_len = dummy_ids.shape[1]
        batch_size = inputs["completion_ids"].size(0)

        # Append dummy token ids to completion_ids (only row 0 gets real ids; rest get pad)
        _pad_id = self.pad_token_id if self.pad_token_id is not None else 0
        dummy_block = torch.full((batch_size, pad_len), _pad_id, dtype=torch.long, device=device)
        dummy_block[0] = dummy_ids[0]
        inputs["completion_ids"] = torch.cat([inputs["completion_ids"], dummy_block], dim=1)

        # Zero masks: ghost tokens are invisible to attention and loss
        zero_mask = torch.zeros((batch_size, pad_len), dtype=torch.long, device=device)
        inputs["completion_mask"] = torch.cat([inputs["completion_mask"], zero_mask], dim=1)

        completion_attn_mask = inputs.get("completion_attn_mask")
        if completion_attn_mask is not None:
            inputs["completion_attn_mask"] = torch.cat([completion_attn_mask, zero_mask], dim=1)
        else:
            real_len = inputs["completion_ids"].size(1) - pad_len
            ones_part = torch.ones((batch_size, real_len), dtype=torch.long, device=device)
            inputs["completion_attn_mask"] = torch.cat([ones_part, zero_mask], dim=1)

        # 🚨 [补丁 2] 由于 beta=0，没有 ref_model，只需针对 old_per_token_logps 补 0 即可
        if inputs.get("old_per_token_logps") is not None:
            inputs["old_per_token_logps"] = torch.cat(
                [inputs["old_per_token_logps"],
                 torch.zeros((batch_size, pad_len), dtype=inputs["old_per_token_logps"].dtype, device=device)],
                dim=1
            )

        return inputs

    def _compute_loss(self, model, inputs):
        # ZeRO-3 Ghost Dummy Image: ensure all ranks enter the visual encoder path
        inputs = self._inject_ghost_image_if_needed(model, inputs)

        # Compute the per-token log probabilities for the model
        prompt_ids, prompt_mask = inputs["prompt_ids"], inputs["prompt_mask"]
        completion_ids, completion_mask = inputs["completion_ids"], inputs["completion_mask"]
        input_ids = torch.cat([prompt_ids, completion_ids], dim=1)
        # attention_mask 必须包含图片 token；completion_mask 是 loss mask，不能拿来当 attention_mask
        completion_attn_mask = inputs.get("completion_attn_mask")
        if completion_attn_mask is None:
            # 兜底：如果没提供，则默认 assistant 非 padding 都可见
            completion_attn_mask = torch.ones_like(completion_ids, dtype=prompt_mask.dtype)
        attention_mask = torch.cat([prompt_mask, completion_attn_mask], dim=1)
        logits_to_keep = completion_ids.size(1)  # we only need to compute the logits for the completion tokens

        # Compute the per_token_logps and the entropy at each position in the completion
        per_token_logps, entropies = self._get_per_token_logps_and_entropies(
            model,
            input_ids,
            attention_mask,
            logits_to_keep,
            compute_entropy=True,
            pixel_values=inputs.get("pixel_values"),
            image_grid_thw=inputs.get("image_grid_thw"),
            num_images=inputs.get("num_images"),
            pixel_attention_mask=inputs.get("pixel_attention_mask"),
            image_sizes=inputs.get("image_sizes"),
            token_type_ids=inputs.get("token_type_ids"),
        )

        if self.top_entropy_quantile < 1.0:
            entropy_mask = self.get_high_entropy_mask(entropies, completion_mask, 1 - self.top_entropy_quantile)
        else:
            entropy_mask = None

        # Compute the KL divergence between the model and the reference model（如有需要）
        if self.beta != 0.0:
            # 如果提供了 ref_per_token_logps，就直接用；否则在此处现算
            ref_per_token_logps = inputs.get("ref_per_token_logps")
            if ref_per_token_logps is None:
                if self.ref_model is not None:
                    ref_per_token_logps, _ = self._get_per_token_logps_and_entropies(
                        self.ref_model,
                        input_ids,
                        attention_mask,
                        logits_to_keep,
                        compute_entropy=False,
                        pixel_values=inputs.get("pixel_values"),
                        image_grid_thw=inputs.get("image_grid_thw"),
                        num_images=inputs.get("num_images"),
                        pixel_attention_mask=inputs.get("pixel_attention_mask"),
                        image_sizes=inputs.get("image_sizes"),
                        token_type_ids=inputs.get("token_type_ids"),
                    )
                else:
                    with self.accelerator.unwrap_model(self.model).disable_adapter():
                        ref_per_token_logps, _ = self._get_per_token_logps_and_entropies(
                            model,
                            input_ids,
                            attention_mask,
                            logits_to_keep,
                            compute_entropy=False,
                            pixel_values=inputs.get("pixel_values"),
                            image_grid_thw=inputs.get("image_grid_thw"),
                            num_images=inputs.get("num_images"),
                            pixel_attention_mask=inputs.get("pixel_attention_mask"),
                            image_sizes=inputs.get("image_sizes"),
                            token_type_ids=inputs.get("token_type_ids"),
                        )
            per_token_kl = (
                torch.exp(ref_per_token_logps - per_token_logps) - (ref_per_token_logps - per_token_logps) - 1
            )

        # Compute the loss
        advantages = inputs["advantages"]
        # When num_iterations == 1 and steps_per_generation <= gradient_accumulation_steps,
        # old_per_token_logps == per_token_logps. In this case we can skip its computation
        # (see _generate_and_score_completions) and instead use per_token_logps.detach().
        # The exception is when using vLLM, where we always compute old_per_token_logps
        # for importance sampling
        old_per_token_logps = inputs.get("old_per_token_logps")
        old_per_token_logps = per_token_logps.detach() if old_per_token_logps is None else old_per_token_logps

        log_ratio = per_token_logps - old_per_token_logps
        if self.importance_sampling_level == "token":
            log_importance_weights = log_ratio
        elif self.importance_sampling_level == "sequence":
            log_importance_weights = (log_ratio * completion_mask).sum(-1) / completion_mask.sum(-1).clamp(min=1.0)
            log_importance_weights = log_importance_weights.unsqueeze(-1)
        else:
            raise ValueError(
                f"Unknown importance sampling level: {self.importance_sampling_level}. Possible values are 'token' "
                "and 'sequence'."
            )
        # From here, log_importance_weights (and all subsequent tensors, coef_1, coef_2, etc.) shape depends on
        # importance_sampling_level: "token" level: (B, T); "sequence" level: (B, 1)

        coef_1 = torch.exp(log_importance_weights)
        coef_2 = torch.clamp(coef_1, 1 - self.epsilon_low, 1 + self.epsilon_high)

        # Two-sided clipping
        if self.args.delta is not None:
            coef_1 = torch.clamp(coef_1, max=self.args.delta)

        per_token_loss1 = coef_1 * advantages.unsqueeze(1)
        per_token_loss2 = coef_2 * advantages.unsqueeze(1)
        per_token_loss = -torch.min(per_token_loss1, per_token_loss2)
        if entropy_mask is not None:
            per_token_loss = per_token_loss * entropy_mask

        if self.use_vllm and self.vllm_importance_sampling_correction and "importance_sampling_ratio" in inputs:
            per_token_loss = per_token_loss * inputs["importance_sampling_ratio"]

        if self.beta != 0.0:
            per_token_loss = per_token_loss + self.beta * per_token_kl

        if self.loss_type == "grpo":
            loss = ((per_token_loss * completion_mask).sum(-1) / completion_mask.sum(-1).clamp(min=1.0)).mean()
            loss = loss / self.args.gradient_accumulation_steps
        elif self.loss_type == "bnpo":
            loss = (per_token_loss * completion_mask).sum() / completion_mask.sum().clamp(min=1.0)
            loss = loss / self.args.gradient_accumulation_steps
        elif self.loss_type == "dr_grpo":
            loss = (per_token_loss * completion_mask).sum() / (per_token_loss.size(0) * self.max_completion_length)
            loss = loss / self.args.gradient_accumulation_steps
        elif self.loss_type == "dapo":
            normalizer = inputs["num_items_in_batch"] / self.accelerator.num_processes
            loss = (per_token_loss * completion_mask).sum() / normalizer
        else:
            raise ValueError(f"Unknown loss type: {self.loss_type}")

        # Log the metrics
        mode = "train" if self.model.training else "eval"

        completion_token_count = completion_mask.sum().clamp(min=1.0)

        def masked_batch_mean(x):
            if x.shape[1] == 1:  # when importance_sampling_level == "sequence"
                return x.mean()
            else:
                return (x * completion_mask).sum() / completion_token_count

        if self.beta != 0.0:
            mean_kl = masked_batch_mean(per_token_kl)
            self._metrics[mode]["kl"].append(self.accelerator.gather(mean_kl).nanmean().item())

        mean_entropy = masked_batch_mean(entropies)
        self._metrics[mode]["entropy"].append(self.accelerator.gather(mean_entropy).nanmean().item())

        # Compute the clipped probability ratios
        is_low_clipped = (coef_1 < 1 - self.epsilon_low) & (advantages.unsqueeze(1) < 0)
        is_high_clipped = (coef_1 > 1 + self.epsilon_high) & (advantages.unsqueeze(1) > 0)
        is_region_clipped = is_low_clipped | is_high_clipped

        low_clip = masked_batch_mean(is_low_clipped.float())
        high_clip = masked_batch_mean(is_high_clipped.float())
        clip_ratio = masked_batch_mean(is_region_clipped.float())

        gathered_low_clip = self.accelerator.gather(low_clip)
        self._metrics[mode]["clip_ratio/low_mean"].append(gathered_low_clip.nanmean().item())
        self._metrics[mode]["clip_ratio/low_min"].append(nanmin(gathered_low_clip).item())
        gathered_high_clip = self.accelerator.gather(high_clip)
        self._metrics[mode]["clip_ratio/high_mean"].append(gathered_high_clip.nanmean().item())
        self._metrics[mode]["clip_ratio/high_max"].append(nanmax(gathered_high_clip).item())
        gathered_clip_ratio = self.accelerator.gather(clip_ratio)
        self._metrics[mode]["clip_ratio/region_mean"].append(gathered_clip_ratio.nanmean().item())
        return loss

    def prediction_step(self, model, inputs, prediction_loss_only, ignore_keys: Optional[list[str]] = None):
        inputs = self._prepare_inputs(inputs)
        with torch.no_grad():
            with self.compute_loss_context_manager():
                loss = self.compute_loss(model, inputs)
            loss = loss.mean().detach()
        return loss, None, None

    def log(self, logs: dict[str, float], start_time: Optional[float] = None) -> None:
        mode = "train" if self.model.training else "eval"
        metrics = {key: sum(val) / len(val) for key, val in self._metrics[mode].items()}  # average the metrics

        # This method can be called both in training and evaluation. When called in evaluation, the keys in `logs`
        # start with "eval_". We need to add the prefix "eval_" to the keys in `metrics` to match the format.
        if mode == "eval":
            metrics = {f"eval_{key}": val for key, val in metrics.items()}

        logs = {**logs, **metrics}
        super().log(logs, start_time)
        self._metrics[mode].clear()

        if self.accelerator.is_main_process and self.log_completions:
            if is_rich_available():
                print_prompt_completions_sample(
                    self._logs["prompt"],
                    self._logs["completion"],
                    self._logs["rewards"],
                    self._logs["advantages"],
                    self.state.global_step,
                    self.num_completions_to_print,
                )

            logging_backends = []
            if self.args.report_to and "wandb" in self.args.report_to and wandb.run is not None:
                logging_backends.append(wandb)
            if self.args.report_to and "trackio" in self.args.report_to:
                logging_backends.append(trackio)

            if logging_backends:
                import pandas as pd

                table = {
                    "step": [str(self.state.global_step)] * len(self._logs["prompt"]),
                    "prompt": self._logs["prompt"],
                    "completion": self._logs["completion"],
                    **self._logs["rewards"],
                    "advantage": self._logs["advantages"],
                }

                df_base = pd.DataFrame(table)
                images_raw = self._logs["images"] or []

                for logging_backend in logging_backends:
                    if images_raw:
                        # Convert images per backend and derive a dataframe that shares base columns
                        if logging_backend is wandb:
                            images = []
                            for image_list in self._logs["images"]:
                                images.append([wandb.Image(image) for image in image_list])
                            df = pd.concat([df_base, pd.Series(images, name="image")], axis=1, copy=False)
                        elif logging_backend is trackio:
                            # TODO: Implement once supported upstream https://github.com/gradio-app/trackio/issues/327
                            logger.info("Skipping image logging for Trackio")
                            df = df_base
                    else:
                        df = df_base

                    if self.wandb_log_unique_prompts:
                        df = df.drop_duplicates(subset=["prompt"])

                    logging_backend.log({"completions": logging_backend.Table(dataframe=df)})

    # Ensure the model card is saved along with the checkpoint
    def _save_checkpoint(self, model, trial):
        if self.args.hub_model_id is None:
            model_name = Path(self.args.output_dir).name
        else:
            model_name = self.args.hub_model_id.split("/")[-1]
        self.create_model_card(model_name=model_name)
        super()._save_checkpoint(model, trial)
