"""
taskcond_diffusion.models.conditioning
=======================================
Task ID embedding and CLIP text prompt encoder.

References
----------
- PromptIR (Potlapalli et al., NeurIPS 2023). arXiv:2306.13090
- DA-CLIP (Luo et al., ICLR 2024). arXiv:2308.01571
- InstructIR (Conde et al., 2024). arXiv:2401.16468

Public API::

    from taskcond_diffusion.models.conditioning import (
        TaskEmbedding,
        TextPromptEncoder,
        TASK_DEFAULT_PROMPTS,
    )
"""

from taskcond_diffusion.models.conditioning.task_embedding import TaskEmbedding
from taskcond_diffusion.models.conditioning.prompt_encoder import (
    TextPromptEncoder,
    TASK_DEFAULT_PROMPTS,
)

__all__ = [
    "TaskEmbedding",
    "TextPromptEncoder",
    "TASK_DEFAULT_PROMPTS",
]
