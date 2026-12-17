# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Training infrastructure for Aevom.

This module provides infrastructure for both DPO (Direct Preference Optimization)
training data collection and GRPO (Group Relative Policy Optimization) RL training.

DPO Training:
    - PromptMode, get_training_prompt: Interactive prompt comparison and voting

GRPO Training (NeMo-Gym Integration):
    - CDDDatasetAdapter: Convert aevom-data-gen to NeMo-Gym format
    - TrainingProfile / resolve_rl_tool_schemas: Declarative tool-parity profiles
    - compute_episode_rewards: Single-contract multi-tier reward computation
    - LLMJudge: Reasoning quality evaluation

The NeMo-Gym resource server lives at training/nemo_gym_wrapper/app.py.
"""

# DPO training components
from api.training.prompts import (
    PromptMode,
    get_training_prompt,
    get_prompt_modes,
    PROMPT_DESCRIPTIONS,
)

# GRPO training components
from api.training.dataset_adapter import (
    CDDDatasetAdapter,
    MoleculePair,
    TrainingTask,
    convert_dataset,
)

from api.training.profiles import (
    TRAINING_PROFILES,
    TrainingProfile,
    get_training_profile,
    resolve_rl_tool_schemas,
    select_rl_active_tools,
)

from api.training.rewards import (
    REWARD_CATALOG,
    TOOL_REWARD_SCHEDULE,
    ToolUsageStats,
    ToolUsageDetector,
    compute_episode_rewards,
    compute_tool_schedule_reward,
    detect_sabotage_type_in_text,
    detect_differentiation,
    extract_final_response_text,
    normalize_ground_truth_for_judge,
    DEFAULT_REWARD_CONFIG,
)

from api.training.judge import (
    LLMJudge,
    JudgePrompts,
    JudgeResult,
    MockJudge,
    evaluate_reasoning,
)

from api.training.verifiers import (
    TaskVerifier,
    VerifierResult,
    VERIFIER_REGISTRY,
    get_verifier,
    list_verifiers,
    verify_episode_by_family,
)

__all__ = [
    # DPO
    "PromptMode",
    "get_training_prompt",
    "get_prompt_modes",
    "PROMPT_DESCRIPTIONS",
    # Dataset
    "CDDDatasetAdapter",
    "MoleculePair",
    "TrainingTask",
    "convert_dataset",
    # Profiles
    "TRAINING_PROFILES",
    "TrainingProfile",
    "get_training_profile",
    "resolve_rl_tool_schemas",
    "select_rl_active_tools",
    # Rewards
    "REWARD_CATALOG",
    "TOOL_REWARD_SCHEDULE",
    "ToolUsageStats",
    "ToolUsageDetector",
    "compute_episode_rewards",
    "compute_tool_schedule_reward",
    "detect_sabotage_type_in_text",
    "detect_differentiation",
    "extract_final_response_text",
    "normalize_ground_truth_for_judge",
    "DEFAULT_REWARD_CONFIG",
    # Judge
    "LLMJudge",
    "JudgePrompts",
    "JudgeResult",
    "MockJudge",
    "evaluate_reasoning",
    # RLVR Verifiers (P3.2)
    "TaskVerifier",
    "VerifierResult",
    "VERIFIER_REGISTRY",
    "get_verifier",
    "list_verifiers",
    "verify_episode_by_family",
]
