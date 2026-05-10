from faster_whisper import WhisperModel
from whisper import utils
from typing import List
from .config import TranscriptionConfig

class WhisperTranscriber:
    def __init__(self, config: TranscriptionConfig):
        self.config = config
        self.model = WhisperModel(
            config.model_name,
            device=config.device,
            compute_type=config.compute_type
        )

    def transcribe(self, input_path: str) -> List:
        """Executa a transcrição e retorna os segmentos."""
        segments, _ = self.model.transcribe(
            input_path,
            language=self.config.language,
            beam_size=self.config.beam_size,
            word_timestamps=self.config.word_timestamps,
            condition_on_previous_text=self.config.condition_on_previous_text,
            log_prob_threshold=self.config.log_prob_threshold,
            no_speech_threshold=self.config.no_speech_threshold,
            log_progress=self.config.log_progress
        )
        return list(segments)

    @staticmethod
    def format_timestamp(seconds: float) -> str:
        """Converte tempo em segundos para string SRT (HH:MM:SS,mmm)."""
        hrs, rem = divmod(seconds, 3600)
        mins, secs = divmod(rem, 60)
        millis = int((secs - int(secs)) * 1000)
        return f"{int(hrs):02d}:{int(mins):02d}:{int(secs):02d},{millis:03d}"

    def write_srt(self, segments: List, output_path: str):
        """Gera o arquivo SRT a partir dos segmentos."""
        with open(output_path, "w", encoding="utf-8") as f:
            for i, seg in enumerate(segments, start=1):
                start_ts = self.format_timestamp(seg.start)
                end_ts = self.format_timestamp(seg.end)
                text = seg.text.strip()
                f.write(f"{i}\n{start_ts} --> {end_ts}\n{text}\n\n")
