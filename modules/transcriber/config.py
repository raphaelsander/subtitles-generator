from dataclasses import dataclass
from typing import Optional

@dataclass
class TranscriptionConfig:
    """Configurações para a transcrição."""
    model_name: str = "large-v3"
    device: str = "cpu"
    compute_type: str = "int8"
    language: Optional[str] = None
    beam_size: int = 5
    word_timestamps: bool = True
    log_prob_threshold: float = -1.0
    no_speech_threshold: float = 0.6
    condition_on_previous_text: bool = False
    log_progress: bool = True
    max_line_count: int = 2
