"""PneumoniaNet: the 50-layer CNN proposed by Alsharif et al.

Architecture transcribed from Table 2 and Figure 3 of "PneumoniaNet: Automated
Detection and Classification of Pediatric Pneumonia Using Chest X-ray Images
and CNN Approach" (Electronics 2021, 10, 2949), page 6.

The published network produces three outputs (normal / bacterial / viral) with
an FC layer followed by softmax. This repository performs binary
normal-vs-pneumonia classification, so the head is a single sigmoid unit; the
softmax and the two extra class logits are therefore collapsed into one output.
Input images come from the project cache, so the spatial size is taken from the
supplied ``input_shape`` (the paper used 256 x 256).
"""

import tensorflow as tf
from tensorflow.keras import layers


def _conv_bn(x, filters, kernel_size, conv_name, bn_name):
    """Conv2D -> BatchNorm, with the paper's Glorot weight initialisation."""
    x = layers.Conv2D(
        filters,
        kernel_size,
        padding="same",
        kernel_initializer="glorot_uniform",
        bias_initializer="zeros",
        name=conv_name,
    )(x)
    return layers.BatchNormalization(name=bn_name)(x)


def _x_block(x, stage, main_filters, skip_filters, post_conv=False):
    """One x-block from Figure 3.

    A three-conv branch (deep features) runs in parallel with a single-conv
    branch (general features). Both branches are batch-normalised, added
    together, passed through ReLU and then max-pooled. Stage 3 has one extra
    3x3 convolution after the addition, as listed in Table 2 (Conv_14).
    """
    shortcut = _conv_bn(
        x,
        skip_filters,
        3,
        conv_name=f"conv_{stage * 4 + 1}",
        bn_name=f"batch_norm_{stage * 4 + 1}",
    )

    y = x
    first_conv = stage * 4 - 2
    for index, filters in enumerate(main_filters):
        y = _conv_bn(
            y,
            filters,
            1,
            conv_name=f"conv_{first_conv + index}",
            bn_name=f"batch_norm_{first_conv + index}",
        )
        if index < len(main_filters) - 1:
            y = layers.ReLU()(y)

    y = layers.Add(name=f"addition_{stage}")([shortcut, y])
    y = layers.ReLU()(y)

    if post_conv:
        y = _conv_bn(y, skip_filters, 3, conv_name="conv_14", bn_name="batch_norm_14")
        y = layers.ReLU()(y)

    return layers.MaxPooling2D(
        pool_size=2, strides=2, padding="same", name=f"max_pool_{stage + 1}"
    )(y)


def build_pneumonianet(input_shape):
    """Build PneumoniaNet for the binary pneumonia task."""
    inputs = layers.Input(shape=input_shape, name="input")

    # Table 2: Conv_1 (48, 3x3) -> BatchNorm_1 -> ReLU -> MaxPool_1
    x = _conv_bn(inputs, 48, 3, conv_name="conv_1", bn_name="batch_norm_1")
    x = layers.ReLU()(x)
    x = layers.MaxPooling2D(pool_size=2, strides=2, padding="same", name="max_pool_1")(x)

    # Conv_2..Conv_5: main 128 -> 64 -> 32 (1x1), skip 32 (3x3)
    x = _x_block(x, stage=1, main_filters=(128, 64, 32), skip_filters=32)

    # Conv_6..Conv_9: main 64 -> 32 -> 16 (1x1), skip 16 (3x3)
    x = _x_block(x, stage=2, main_filters=(64, 32, 16), skip_filters=16)

    # Conv_10..Conv_14: main 128 -> 64 -> 32 (1x1), skip 32 (3x3),
    # followed by the extra 3x3 convolution Conv_14 after the addition.
    x = _x_block(
        x,
        stage=3,
        main_filters=(128, 64, 32),
        skip_filters=32,
        post_conv=True,
    )

    # FC layer + classification layer. The paper uses Dense(3) + softmax;
    # binary classification uses the equivalent Dense(1) + sigmoid.
    x = layers.Flatten(name="flatten")(x)
    outputs = layers.Dense(
        1,
        activation="sigmoid",
        kernel_initializer="glorot_uniform",
        bias_initializer="zeros",
        name="fc",
    )(x)

    return tf.keras.Model(inputs, outputs, name="pneumonianet")
