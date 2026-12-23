def reference(key, value, slots, initial):
    """CPU oracle for distinct, in-range physical slots. Leave unused rows intact."""
    out = initial.clone()
    blocks, offsets = slots // 256, slots % 256
    out[0, blocks, offsets] = key
    out[1, blocks, offsets] = value
    return out
