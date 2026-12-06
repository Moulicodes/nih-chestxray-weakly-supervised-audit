import tensorflow as tf

# =========================================================================
# 1. WANG ET AL. (2017) WEIGHTED CROSS-ENTROPY LOSS (W-CEL)
# =========================================================================
def get_wang_wcel_loss(train_df, pathology_cols):
    """
    Implements Equation (1) from Wang et al. (2017):
        L_W-CEL = beta_P * sum_{y=1} -ln(f(x)) + beta_N * sum_{y=0} -ln(1 - f(x))
    where:
        beta_P = (|P| + |N|) / |P|
        beta_N = (|P| + |N|) / |N|
    Computed across the training set per pathology for numerical stability on rare classes.
    """
    total_samples = float(len(train_df))
    pos_counts = train_df[pathology_cols].sum().values.astype('float32')
    neg_counts = total_samples - pos_counts

    beta_p = tf.constant(total_samples / (pos_counts + 1e-6), dtype=tf.float32)
    beta_n = tf.constant(total_samples / (neg_counts + 1e-6), dtype=tf.float32)

    def wcel_loss(y_true, y_pred):
        y_true = tf.cast(y_true, tf.float32)
        y_pred = tf.cast(y_pred, tf.float32)
        y_pred = tf.clip_by_value(y_pred, 1e-7, 1.0 - 1e-7)

        pos_term = beta_p * y_true * (-tf.math.log(y_pred))
        neg_term = beta_n * (1.0 - y_true) * (-tf.math.log(1.0 - y_pred))
        return tf.reduce_mean(pos_term + neg_term)

    return wcel_loss

# =========================================================================
# 2. MULTI-LABEL FOCAL LOSS (FOR PHASE 3 ABLATION STUDY)
# =========================================================================
def get_multilabel_focal_loss(gamma=2.0, alpha=0.25):
    """
    Standard multi-label binary focal loss to down-weight easy negatives.
    """
    def focal_loss(y_true, y_pred):
        y_true = tf.cast(y_true, tf.float32)
        y_pred = tf.cast(y_pred, tf.float32)
        y_pred = tf.clip_by_value(y_pred, 1e-7, 1.0 - 1e-7)

        bce = - (y_true * tf.math.log(y_pred) + (1.0 - y_true) * tf.math.log(1.0 - y_pred))
        p_t = y_true * y_pred + (1.0 - y_true) * (1.0 - y_pred)
        alpha_factor = y_true * alpha + (1.0 - y_true) * (1.0 - alpha)
        modulating_factor = tf.pow(1.0 - p_t, gamma)

        return tf.reduce_mean(alpha_factor * modulating_factor * bce)

    return focal_loss