"""
Wrapper to run OWQ's main.py with compatibility patches for newer model
architectures.  All OWQ source files remain untouched.

Patches applied:
  1. parsing_layers      — includes model.model.rotary_emb in pre_layers so it
                           is moved to GPU for models that put it at the model
                           level (LLaMA 3.2+, Qwen3).
  2. processing_arguments — adds 'position_embeddings' to inp_kwargs for Qwen3,
                           which computes cos/sin at the model level and passes
                           them as kwargs to each decoder layer (transformers
                           >= 4.51).  Without this the Catcher never records
                           them and layers receive None, crashing with:
                           TypeError: cannot unpack non-iterable NoneType.
  3. Catcher.__getattr__ — Qwen3 reads `decoder_layer.attention_type` before
                           calling forward. OWQ's Catcher wraps the layer but
                           does not forward attribute lookups, causing
                           AttributeError. We proxy unknown attrs to the inner
                           module via nn.Module.__getattr__.
"""

import sys
import os
import runpy
import torch.nn as nn

_repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
owq_dir = os.path.join(_repo_root, "third_party", "owq")
sys.path.insert(0, owq_dir)

# patch 1: include the model-level rotary embedding in pre_layers
import owq.utils.misc as _misc  # noqa: E402

_orig_parsing_layers = _misc.parsing_layers


def _patched_parsing_layers(model, meta):
    layers, pre_layers, post_layers = _orig_parsing_layers(model, meta)
    if hasattr(model, "model") and hasattr(model.model, "rotary_emb"):
        if model.model.rotary_emb not in pre_layers:
            pre_layers.append(model.model.rotary_emb)
    return layers, pre_layers, post_layers


_misc.parsing_layers = _patched_parsing_layers

# patch 2: capture the position_embeddings kwarg that newer transformers pass to each decoder layer, otherwise layers receive None
_orig_processing_arguments = _misc.processing_arguments


def _patched_processing_arguments(args):
    # alias qwen models to the llama config and chdir into the owq dir for this call only so its model_config.json is found
    orig_model = args.model
    if "qwen" in args.model.lower():
        args.model = "llama"
    orig_cwd = os.getcwd()
    try:
        os.chdir(owq_dir)
        meta = _orig_processing_arguments(args)
    finally:
        os.chdir(orig_cwd)
        args.model = orig_model
    # every llama-family model on transformers 4.51 or newer needs the position_embeddings kwarg recorded, and older checkpoints ignore the extra key
    _ml = orig_model.lower()
    if (
        any(k in _ml for k in ("qwen", "llama", "vicuna"))
        and "position_embeddings" not in meta["inp_kwargs"]
    ):
        meta["inp_kwargs"].append("position_embeddings")
    return meta


_misc.processing_arguments = _patched_processing_arguments

# patch 3: OWQ's Catcher never forwards attribute lookups to the wrapped layer, so proxy them through nn.Module.__getattr__ for models that read layer attributes before forward

_orig_module_getattr = nn.Module.__getattr__


def _proxying_getattr(self, name: str):
    try:
        return _orig_module_getattr(self, name)
    except AttributeError:
        # only proxy when the instance wraps a module, like OWQ's Catcher
        inner = self.__dict__.get("_modules", {}).get("module")
        if inner is not None and hasattr(inner, name):
            return getattr(inner, name)
        raise


nn.Module.__getattr__ = _proxying_getattr

# patch 4: cap the calibration sequence length to 2048 so activation buffers fit in GPU memory on large-context models
_MAX_CALIB_SEQLEN = 2048

import owq.utils.modelutils as _modelutils  # noqa: E402

_orig_get_hfmodel = _modelutils.get_hfmodel


def _patched_get_hfmodel(model_name_or_path, dtype="auto", **kw):
    model = _orig_get_hfmodel(model_name_or_path, dtype=dtype, **kw)
    mpe = getattr(model.config, "max_position_embeddings", None)
    if mpe and mpe > _MAX_CALIB_SEQLEN:
        print(
            f"[patch] Capping max_position_embeddings {mpe} → {_MAX_CALIB_SEQLEN} for calibration"
        )
        model.config.max_position_embeddings = _MAX_CALIB_SEQLEN
    return model


_modelutils.get_hfmodel = _patched_get_hfmodel

# run OWQ main.py

runpy.run_path(os.path.join(owq_dir, "main.py"), run_name="__main__")
