#!/usr/bin/env python3
"""Classification head for a pretrained feature extractor"""
from tensorflow import keras as K


def add_classification_head(base_model, num_classes):
    """
    Attaches a custom classification head to a pretrained feature extractor.

    base_model: Keras Model whose output is a pooled feature vector
    num_classes: number of output classes

    Returns: a new Keras Model ready for classification
    """
    inputs = base_model.input
    x = base_model.output

    x = K.layers.Dense(128, activation='relu')(x)
    outputs = K.layers.Dense(num_classes, activation='softmax')(x)

    return K.models.Model(inputs=inputs, outputs=outputs)
