"""State-conditioned ACT: transformer CVAE and timestamped temporal ensembling.

Actions are task-space XYZ and jaw opening, not unchecked motor commands.
The phase machine, perception, numerical IK and execution remain separate.
"""

from collections import deque

import numpy as np
import torch
from torch import nn

OBSERVATION_DIM = 20
ACTION_DIM = 4


def observation_vector(sample):
    phase = int(sample["phase"])
    if phase not in range(8):
        raise ValueError("Unknown can phase")
    center = np.asarray(sample["can_m"])
    result = np.r_[
        (np.asarray(sample["hand_m"]) - center) / 0.2,
        sample["opening_m"] / 0.08,
        np.zeros(3),
        (np.asarray(sample["phase_goal_m"]) - center) / 0.2,
        sample["diameter_m"] / 0.2,
        sample["height_m"] / 0.2,
        np.eye(8)[phase],
    ].astype(np.float32)
    if result.shape != (OBSERVATION_DIM,) or not np.isfinite(result).all():
        raise ValueError("Invalid ACT observation")
    return result


class ACT(nn.Module):
    """Compact low-dimensional ACT; no image backbone or pretrained weights."""

    def __init__(self, horizon=8, width=64, latent=8):
        super().__init__()
        self.horizon, self.width, self.latent = horizon, width, latent
        self.obs = nn.Linear(OBSERVATION_DIM, width)
        self.action = nn.Linear(ACTION_DIM, width)
        self.cls = nn.Parameter(torch.randn(1, 1, width) * 0.02)
        self.posterior_position = nn.Parameter(torch.randn(horizon + 2, width) * 0.02)
        layer = nn.TransformerEncoderLayer(
            width, 4, width * 4, dropout=0, batch_first=True
        )
        self.encoder = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
        self.statistics = nn.Linear(width, latent * 2)
        self.style = nn.Linear(latent, width)
        self.queries = nn.Parameter(torch.randn(horizon, width) * 0.02)
        decoder = nn.TransformerDecoderLayer(
            width, 4, width * 4, dropout=0, batch_first=True
        )
        self.decoder = nn.TransformerDecoder(decoder, 2)
        self.output = nn.Linear(width, ACTION_DIM)

    def forward(self, observation, actions=None, valid=None):
        batch = len(observation)
        obs = self.obs(observation).unsqueeze(1)
        kl = observation.new_zeros(())
        if actions is None:
            z = observation.new_zeros(batch, self.latent)
        else:
            tokens = torch.cat(
                [self.cls.expand(batch, -1, -1), obs, self.action(actions)], 1
            )
            mask = None
            if valid is not None:
                mask = torch.cat(
                    [
                        torch.zeros(batch, 2, dtype=torch.bool, device=valid.device),
                        ~valid,
                    ],
                    1,
                )
            encoded = self.encoder(
                tokens + self.posterior_position, src_key_padding_mask=mask
            )
            mu, logvar = self.statistics(encoded[:, 0]).chunk(2, -1)
            logvar = logvar.clamp(-10, 10)
            z = mu + torch.exp(logvar * 0.5) * torch.randn_like(mu)
            kl = (-0.5 * (1 + logvar - mu.square() - logvar.exp())).sum(-1).mean()
        memory = torch.cat([obs, self.style(z).unsqueeze(1)], 1)
        query = self.queries.unsqueeze(0).expand(batch, -1, -1)
        return self.output(self.decoder(query, memory)), kl

    def objective(self, observations, actions, valid, beta=0.01):
        predictions, kl = self(observations, actions, valid)
        error = (predictions - actions).abs().mean(-1)
        reconstruction = (error * valid).sum() / valid.sum().clamp_min(1)
        prior, _ = self(observations)
        prior_error = (
            (prior - actions).abs().mean(-1) * valid
        ).sum() / valid.sum().clamp_min(1)
        return (
            reconstruction + 0.5 * prior_error + beta * kl,
            reconstruction.detach(),
            kl.detach(),
        )


class TemporalEnsemble:
    """Blend only predictions referring to the same control tick and phase.

    Newer predictions get more weight. A phase transition clears old chunks
    so an old open-gripper prediction cannot dilute a close/release command.
    """

    def __init__(self, horizon=8, decay=0.5):
        self.horizon, self.decay = horizon, decay
        self.chunks = deque(maxlen=horizon)
        self.phase = None

    def add(self, tick, actions, phase):
        actions = np.asarray(actions, float)
        if (
            actions.shape != (self.horizon, ACTION_DIM)
            or not np.isfinite(actions).all()
        ):
            raise ValueError("Invalid action chunk")
        if self.phase != phase:
            self.chunks.clear()
            self.phase = phase
        if self.chunks and tick <= self.chunks[-1][0]:
            raise ValueError("Chunk ticks must increase")
        self.chunks.append((tick, actions.copy()))

    def at(self, tick, phase):
        if phase != self.phase:
            raise ValueError("No chunk for this phase")
        active = [
            (tick - start, chunk[tick - start])
            for start, chunk in self.chunks
            if 0 <= tick - start < len(chunk)
        ]
        if not active:
            raise ValueError("Action chunk expired; observe and predict again")
        ages, values = zip(*active)
        weights = np.exp(-self.decay * np.asarray(ages))
        return np.average(values, axis=0, weights=weights)


class ChunkPolicy:
    def __init__(self, checkpoint):
        cp = torch.load(checkpoint, weights_only=True, map_location="cpu")
        if cp.get("task") != "can_act_state_v3":
            raise ValueError("Expected a can ACT checkpoint")
        self.model = ACT(cp["horizon"], cp["width"], cp["latent"])
        self.model.load_state_dict(cp["state_dict"])
        self.model.eval()
        self.ensemble = TemporalEnsemble(cp["horizon"])
        self.tick = 0

    def __call__(self, sample):
        with torch.inference_mode():
            chunk, _ = self.model(torch.from_numpy(observation_vector(sample)[None]))
        # Explicit metre scales are shared by generation, training and inference.
        actions = chunk[0].numpy() * [0.2, 0.2, 0.2, 0.08]
        actions[:, :3] += np.asarray(sample["hand_m"])
        self.ensemble.add(self.tick, actions, sample["phase"])
        result = self.ensemble.at(self.tick, sample["phase"])
        self.tick += 1
        return result
