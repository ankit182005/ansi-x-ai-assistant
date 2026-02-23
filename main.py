import torch

from model.transformer import AnsixTransformer

from tokenizer.tokenizer import AnsixTokenizer


texts = [

    "React is frontend library",

    "Spring Boot is backend",

    "Transformer is powerful"

]


tokenizer = AnsixTokenizer()

tokenizer.build_vocab(texts)


vocab_size = tokenizer.vocab_size


model = AnsixTransformer(vocab_size)


sample = tokenizer.encode(

    "React is powerful"

)


input_tensor = torch.tensor(

    [sample]

)


output = model(input_tensor)


print("Output shape:")

print(output.shape)