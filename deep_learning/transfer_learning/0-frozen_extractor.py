#!/usr/bin/env python3
"""Frozen feature extractor using MobileNetV2"""
from tensorflow import keras as K


def build_feature_extractor():
    """
    Loads MobileNetV2 pretrained on ImageNet, removes its classification
    head, freezes the base, and adds a GlobalAveragePooling2D layer.

    Returns: a Keras Model outputting features from input images.
    """
    base_model = K.applications.MobileNetV2(
        weights='imagenet',
        input_shape=(224, 224, 3),
        include_top=False
    )
    base_model.trainable = False

    inputs = K.Input(shape=(224, 224, 3))
    x = base_model(inputs, training=False)
    x = K.layers.GlobalAveragePooling2D()(x)

    model = K.models.Model(inputs=inputs, outputs=x)
    return model
