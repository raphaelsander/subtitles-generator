import ffmpeg
import os
import sys

class AudioExtractor:
    """
    Class to extract audio from video file and save as WAV format.
    """

    def __init__(self, input_path: str, output_path: str):
        """
        :param input_path: path to the input video file
        :param output_path: path to save the output WAV file
        """
        self.input_path = input_path
        self.output_path = output_path
        self.audio_codec = 'libmp3lame' # codec MP3
        self.bitrate = '192k'

    def validate_input(self):
        """Checks if the input video file exists."""
        if not os.path.isfile(self.input_path):
            raise FileNotFoundError(f"Video file not found: {self.input_path}")

    def extract(self):
        """Execute the audio extraction using ffmpeg."""
        self.validate_input()
        try:
            (
                ffmpeg
                .input(self.input_path)
                .output(
                    self.output_path,
                    format='mp3',
                    acodec=self.audio_codec,
                    audio_bitrate=self.bitrate
                )
                .run(overwrite_output=True)
            )
            print(f"Audio extracted with success to: {self.output_path}")
            return self.output_path
        except ffmpeg.Error as err:
            print("Error during audio extract:", err.stderr.decode(), file=sys.stderr)
            sys.exit(1)
