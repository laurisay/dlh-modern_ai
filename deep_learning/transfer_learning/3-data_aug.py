#!/usr/bin/env python3
"""Data augmentation pipeline for transfer learning"""
from tensorflow import keras as K


def build_data_augmentation():
    """
    Creates a Keras Sequential model containing common image
    data augmentation operations.

    Returns: the Sequential augmentation model
    """
    return K.Sequential([
        K.layers.RandomFlip("horizontal", seed=42),
        K.layers.RandomRotation(0.15, seed=42),
        K.layers.RandomZoom(0.15, seed=42),
        K.layers.RandomContrast(0.1, seed=42),
    ])
