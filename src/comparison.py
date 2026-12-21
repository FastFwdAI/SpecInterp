"""Common generation API over the unchanged tree and AR engines.

Pass independent KV adapters with matching vocabularies and model settings.
This API returns tokens and diagnostics; it is not a timing/quality evaluator.
"""
from kv import engine
from tree import TorchRNG


def generate(drafter, target, condition, method, *, seed=0, n_tokens=None,
             branching=(2, 2, 1, 1), round_mode="batched", round_opts=None):
    """Return (tokens, metadata).  method: 'ar', 'specinfer', 'tilt-mcsd:<s>' / 'specinterp:<s>', 'tilt-mcsd-ref:<s>',
    'lenient:<l>', 'cactus:<delta>', 'mix:<lam>', 'cascade:<theta>'."""
    if method == "ar":
        tokens, info = engine.run_ar_kv(target, condition, n_tokens=n_tokens, seed=seed)
    else:
        import verifiers
        kind, knob = verifiers.parse_verifier(method)
        if kind not in {"specinfer", "tilt-mcsd", "tilt-mcsd-ref", "lenient",
                        "cactus", "mix", "cascade"}:
            raise ValueError(f"unsupported method {method!r}")
        D, T = engine.KVRole(drafter, "drafter"), engine.KVRole(target, "target")
        tokens, rounds = engine.generate_kv(
            D, T, condition, branching, method, TorchRNG(seed), n_tokens=n_tokens,
            node_logs=False, round_mode=round_mode, round_opts=round_opts)
        info = {"summary": engine.summarize(rounds), "rounds": rounds}
    metadata = {"method": method, "seed": seed, "diagnostics": info,
                "timing_scope": "generation API only; not a benchmark"}
    if method.split(":", 1)[0] in ("tilt-mcsd", "tilt-mcsd-ref", "specinterp"):
        import tilt_mcsd
        metadata["tilt_configuration"] = tilt_mcsd.configuration()
    return tokens, metadata
