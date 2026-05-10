import srt
from transformers import MarianMTModel, MarianTokenizer

class SubtitleTranslator:
    def __init__(self, model_name: str = "Helsinki-NLP/opus-mt-tc-big-en-pt"):
        """
        Inicializa o tradutor carregando o tokenizer e o modelo.
        """
        self.tokenizer = MarianTokenizer.from_pretrained(model_name)
        self.model = MarianMTModel.from_pretrained(model_name)
        self.subs = []  # lista de objetos Subtitle

    def load(self, input_srt: str) -> None:
        """
        Lê e faz o parse do arquivo .srt para a lista de legendas.
        """
        with open(input_srt, encoding="utf-8") as f:
            self.subs = list(srt.parse(f.read()))

    def translate(self) -> None:
        """
        Traduz cada legenda da lista self.subs do idioma de entrada
        (inglês) para o idioma do modelo (português).
        """
        for sub in self.subs:
            batch = self.tokenizer([sub.content], return_tensors="pt", padding=True)
            gen = self.model.generate(**batch)
            # atualiza o conteúdo da legenda traduzida
            sub.content = self.tokenizer.batch_decode(gen, skip_special_tokens=True)[0]

    def save(self, output_srt: str) -> None:
        """
        Compõe e salva as legendas traduzidas em um novo arquivo .srt.
        """
        with open(output_srt, "w", encoding="utf-8") as f:
            f.write(srt.compose(self.subs))
