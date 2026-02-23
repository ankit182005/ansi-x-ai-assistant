import json

class AnsixTokenizer:

    def __init__(self):

        self.word2id = {}

        self.id2word = {}

        self.vocab_size = 0


    def build_vocab(self, texts):

        words = set()

        for text in texts:

            for word in text.split():

                words.add(word.lower())


        self.word2id = {

            word: idx+1 for idx, word in enumerate(words)

        }

        self.word2id["<PAD>"] = 0

        self.word2id["<UNK>"] = len(self.word2id)


        self.id2word = {

            idx: word for word, idx in self.word2id.items()

        }

        self.vocab_size = len(self.word2id)


    def encode(self, text):

        return [

            self.word2id.get(word.lower(), self.word2id["<UNK>"])

            for word in text.split()

        ]


    def decode(self, ids):

        return " ".join(

            self.id2word.get(i, "<UNK>") for i in ids

        )


    def save(self, path):

        with open(path, "w") as f:

            json.dump(self.word2id, f)


    def load(self, path):

        with open(path, "r") as f:

            self.word2id = json.load(f)

        self.id2word = {

            int(idx): word for word, idx in self.word2id.items()

        }

        self.vocab_size = len(self.word2id)