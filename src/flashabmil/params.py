"""Shared limits and the error raised for configurations the kernels don't cover."""

MAX_WIDTH = 256  # cap on the pooled width and attention_dim (the gate's weight tiles must fit on-chip)


class UnsupportedConfig(ValueError):
    pass
