"""Image-level benchmark on the person-separated HaGRIDv2 test images (runs on Colab).

`metrics` is pure numpy and is what the numbers in the report come from; `run` fetches the
images, runs each model once into a prediction cache and scores the cache. See README.md.
"""
