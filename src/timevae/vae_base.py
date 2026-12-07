import tensorflow as tf
from tensorflow.keras.layers import Layer
from tensorflow.keras.metrics import Mean
from tensorflow.keras.models import Model


class Sampling(Layer):
    def call(self, inputs):
        mean, log_variance = inputs
        noise = tf.random.normal(tf.shape(mean), dtype=mean.dtype)
        return mean + tf.exp(0.5 * log_variance) * noise


class BaseVariationalAutoencoder(Model):
    def __init__(self, seq_len, feat_dim, latent_dim, reconstruction_wt=3.0, batch_size=16, **kwargs):
        super().__init__(**kwargs)
        self.seq_len = seq_len
        self.feat_dim = feat_dim
        self.latent_dim = latent_dim
        self.reconstruction_wt = reconstruction_wt
        self.batch_size = batch_size
        self.loss_tracker = Mean(name="loss")
        self.reconstruction_tracker = Mean(name="reconstruction_loss")
        self.kl_tracker = Mean(name="kl_loss")

    @property
    def metrics(self):
        return [self.loss_tracker, self.reconstruction_tracker, self.kl_tracker]

    def call(self, inputs, training=False):
        _, _, latent = self.encoder(inputs, training=training)
        return self.decoder(latent, training=training)

    def _losses_for_batch(self, data, training):
        values, _, mask = tf.keras.utils.unpack_x_y_sample_weight(data)
        if mask is None:
            mask = tf.ones_like(values)
        else:
            mask = tf.cast(mask[..., None], values.dtype)
        values = values * mask
        mean, log_variance, latent = self.encoder(values, training=training)
        outputs = self.decoder(latent, training=training)
        errors = tf.math.squared_difference(values, outputs) * mask
        per_record = tf.math.divide_no_nan(
            tf.reduce_sum(errors, axis=(1, 2)), tf.reduce_sum(mask, axis=(1, 2)),
        )
        reconstruction = tf.reduce_mean(per_record)
        kl = tf.reduce_mean(tf.reduce_sum(
            0.5 * (tf.exp(log_variance) + tf.square(mean) - 1 - log_variance), axis=1))
        return self.reconstruction_wt * reconstruction + kl, reconstruction, kl

    def _update_metrics(self, losses):
        for metric, value in zip(self.metrics, losses):
            metric.update_state(value)
        return {metric.name: metric.result() for metric in self.metrics}

    def train_step(self, data):
        with tf.GradientTape() as tape:
            losses = self._losses_for_batch(data, training=True)
        gradients = tape.gradient(losses[0], self.trainable_variables)
        self.optimizer.apply_gradients(zip(gradients, self.trainable_variables))
        return self._update_metrics(losses)

    def test_step(self, data):
        return self._update_metrics(self._losses_for_batch(data, training=False))
