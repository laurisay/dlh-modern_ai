#!/usr/bin/env python3
"""Unfreeze top layers of a base model for fine-tuning"""


def unfreeze_top_layers(model, n_layers):
    """
    Unfreezes the last n_layers of the base model inside a transfer
    learning pipeline, leaving the rest frozen.

    model: full Keras Model with a base model as its second layer,
           or the base model itself
    n_layers: number of last layers in the base model to unfreeze

    Returns: None
    """
    if len(model.layers) > 1 and hasattr(model.layers[1], 'layers'):
        base_model = model.layers[1]
    else:
        base_model = model

    for layer in base_model.layers:
        layer.trainable = False

    for layer in base_model.layers[-n_layers:]:
        layer.trainable = True
