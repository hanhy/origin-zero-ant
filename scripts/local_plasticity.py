"""Episode-local Hebbian updates for the fixed-topology Ant policy."""
import jax.numpy as jnp


class PlasticPolicy:
    def __init__(self, obs, hidden, acts, scale, config):
        self.obs, self.hidden, self.acts = obs, hidden, acts
        self.split = (obs + 1) * hidden
        self.size = self.split + (hidden + 1) * acts
        self.scale, self.config = scale, config
        self.rule = config["plasticity"]

    def reset(self, genome):
        return genome[..., :self.size]

    def step(self, genome, weights, obs, enabled=True):
        first, second = jnp.split(weights, [self.split])
        first = first.reshape(self.obs + 1, self.hidden)
        second = second.reshape(self.hidden + 1, self.acts)
        bound = self.config["observation_clip"]
        x = jnp.clip(obs * self.scale, -bound, bound)
        h = jnp.tanh(x @ first[:-1] + first[-1])
        y = jnp.tanh(h @ second[:-1] + second[-1])
        command = self.config["output_gain"] * y
        if not enabled:
            return command, weights
        eta = self.rule["rate_scale"] * jnp.tanh(genome[self.size:])
        # Only synapses learn within an episode. Biases are evolved and fixed.
        first = first.at[:-1].add(eta[0] * jnp.outer(x, h))
        second = second.at[:-1].add(eta[1] * jnp.outer(h, y))
        proposed = jnp.concatenate((first.ravel(), second.ravel()))
        initial = self.reset(genome)
        radius = self.rule["radius"]
        return command, jnp.clip(proposed, initial - radius, initial + radius)
