import tensorflow as tf
from tensorflow.keras import layers, models, applications

# =========================================================================
# 1. LOG-SUM-EXP (LSE) POOLING LAYER (WANG ET AL., 2017 FIG. 4)
# =========================================================================
class LogSumExpPooling2D(layers.Layer):
    """
    Smooth approximation between Average and Max pooling:
        x_p = (1 / r) * log( (1 / S^2) * sum_{i,j} exp(r * x_{i,j}) )
    """
    def __init__(self, r=5.0, **kwargs):
        super().__init__(**kwargs)
        self.r = r

    def call(self, inputs):
        # inputs shape: (batch, height, width, channels)
        # Subtract max for numerical stability before exp()
        x_max = tf.reduce_max(inputs, axis=[1, 2], keepdims=True)
        exp_term = tf.exp(self.r * (inputs - x_max))
        mean_exp = tf.reduce_mean(exp_term, axis=[1, 2], keepdims=False)
        return tf.squeeze(x_max, axis=[1, 2]) + (1.0 / self.r) * tf.math.log(mean_exp + 1e-8)

    def get_config(self):
        config = super().get_config()
        config.update({"r": self.r})
        return config

# =========================================================================
# 2. UNIFIED DCNN ARCHITECTURE (RESNET-50 + TRANSITION LAYER + POOLING)
# =========================================================================
def build_wang_baseline_model(
    num_classes=14,
    input_shape=(224, 224, 3),
    backbone_name='resnet50',
    pooling_type='ave',
    transition_filters=2048
):
    """
    Builds the exact weakly-supervised classification & localization architecture
    from Wang et al. (CVPR 2017, Section 3.1 & Figure 4):
      1. Pre-trained CNN backbone (ResNet-50 or DenseNet-121) without top layers
      2. Transition Conv2D layer (transforms activations to S x S x D)
      3. Global Pooling layer ('ave', 'max', or 'lse')
      4. Prediction Dense layer with Sigmoid activation
    """
    inputs = layers.Input(shape=input_shape, name='xray_input')

    if backbone_name == 'resnet50':
        backbone = applications.ResNet50(
            weights='imagenet', include_top=False, input_tensor=inputs
        )
    elif backbone_name == 'densenet121':
        backbone = applications.DenseNet121(
            weights='imagenet', include_top=False, input_tensor=inputs
        )
    else:
        raise ValueError(f"Unsupported backbone: {backbone_name}")

    # Spatial feature map from backbone (e.g., 7 x 7 x 2048 for ResNet-50)
    backbone_features = backbone.output

    # Transition Layer (named explicitly so localization.py can extract activations)
    transition_out = layers.Conv2D(
        filters=transition_filters,
        kernel_size=(1, 1),
        strides=(1, 1),
        padding='same',
        activation='relu',
        name='transition_layer'
    )(backbone_features)

    # Pooling Layer (AVE, MAX, or LSE as compared in Figure 4)
    if pooling_type == 'ave':
        pooled = layers.GlobalAveragePooling2D(name='global_pool')(transition_out)
    elif pooling_type == 'max':
        pooled = layers.GlobalMaxPooling2D(name='global_pool')(transition_out)
    elif pooling_type == 'lse':
        pooled = LogSumExpPooling2D(r=5.0, name='global_pool')(transition_out)
    else:
        raise ValueError(f"Unsupported pooling_type: {pooling_type}")

    pooled = layers.Dropout(0.2, name='head_dropout')(pooled)

    # Prediction Layer (named explicitly so localization.py can extract inner-product weights)
    predictions = layers.Dense(
        units=num_classes,
        activation='sigmoid',
        name='prediction_layer'
    )(pooled)

    model = models.Model(inputs=inputs, outputs=predictions, name=f"wang_{backbone_name}_{pooling_type}")
    return model, backbone