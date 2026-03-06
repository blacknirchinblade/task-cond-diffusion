"""
taskcond_diffusion.models.conditioning
========================================
Conditioning modules: task ID embedding and CLIP text prompt encoder.

References:
    - Task embedding: PromptIR (Potlapalli et al., NeurIPS 2023) arXiv:2306.13090
    - Prompt conditioning: DA-CLIP (Luo et al., ICLR 2024) arXiv:2308.01316
    - InstructIR (Conde & Timofte, ECCV 2024) arXiv:2401.16557

Public API::

    from taskcond_diffusion.models.conditioning import TaskEmbedding, TextPromptEncoder
"""

from taskcond_diffusion.models.conditioning.prompt_encoder import TextPromptEncoder
from taskcond_diffusion.models.conditioning.task_embedding import TaskEmbedding

__all__ = ["TaskEmbedding", "TextPromptEncoder"]
