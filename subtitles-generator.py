import argparse
from modules.audio_extractor import AudioExtractor
from modules.transcriber.config import TranscriptionConfig
from modules.transcriber.whisper_transcriber import WhisperTranscriber
from modules.translate_subtitle import SubtitleTranslator


def parse_args():
    parser = argparse.ArgumentParser(
        description="Generate subtitles from a video file."
    )
    parser.add_argument("--input-file", required=True, help="Video file path.")
    parser.add_argument(
        "--output-file",
        help="Output SRT file path. If not provided, it will" \
             "be generated with the same name as the input file."
    )
    
    return parser.parse_args()

def main():
    args = parse_args()

    # extract audio from video file
    # extractor = AudioExtractor(args.input_file, args.input_file.rsplit('.', 1)[0] + '.mp3')
    # audio_path = extractor.extract()

    # config transcription faster-whisper
    cfg = TranscriptionConfig()
    transcriber = WhisperTranscriber(cfg)

    # transcribe audio file and save as SRT
    segments = transcriber.transcribe(args.input_file)
    if not args.output_file:
        args.output_file = args.input_file.rsplit('.', 1)[0] + '.srt'
    transcriber.write_srt(segments, args.output_file)
    print(f"File SRT saved: {args.output_file}")

    # translate subtitles
    translator = SubtitleTranslator()
    translator.load(args.input_file.rsplit('.', 1)[0] + '.srt')
    translator.translate()
    translator.save(args.input_file.rsplit('.', 1)[0] + '.pt-BR.srt')
    print(f"Translated subtitles saved: {args.input_file.rsplit('.', 1)[0]}.pt-BR.srt")

if __name__ == '__main__':
    main()
