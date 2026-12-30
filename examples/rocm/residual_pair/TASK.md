# Fuse two BF16 residual additions

Write a {language.title} implementation of `run(x, ffn, shared)` in
`solution/kernel.py`. The inputs are contiguous BF16 tensors of equal shape
`[tokens, 7168]` on one GPU. Return a fresh contiguous BF16 tensor with the
result of `(x + ffn) + shared`. Round the first sum to BF16 before adding
`shared`. Keep the inputs unchanged. This is the residual addition at a
pipeline boundary of Kimi-K3.1-Pro, benchmarked independently of the model.

{language.language_rule}
