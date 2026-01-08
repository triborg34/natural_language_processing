def make_crt_id(label: int) -> str:
    return f"CRT-{label:03d}"

def make_sub_id(crt: int, sub: int) -> str:
    return f"CRT-{crt:03d}-SUB-{sub:02d}"