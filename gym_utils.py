import time

import numpy as np
import gymnasium as gym
from gymnasium import spaces

from gym_super_mario_bros.smb_env import SuperMarioBrosEnv
from gym_super_mario_bros.actions import SIMPLE_MOVEMENT, RIGHT_ONLY, COMPLEX_MOVEMENT  # noqa: F401

from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv
from stable_baselines3.common.evaluation import evaluate_policy

import matplotlib.pyplot as plt
from matplotlib import colors
import imageio

from smb_utils import smb_grid

# NES joypad bit masks
_BUTTON_MASK = {
    "right": 0b10000000,
    "left": 0b01000000,
    "down": 0b00100000,
    "up": 0b00010000,
    "start": 0b00001000,
    "select": 0b00000100,
    "B": 0b00000010,
    "A": 0b00000001,
    "NOOP": 0,
}


class SMBRamEnv(gym.Env):
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 60}

    def __init__(
        self,
        world=1,
        stage=1,
        crop_dim=(0, 16, 0, 13),
        n_stack=4,
        n_skip=4,
        actions=SIMPLE_MOVEMENT,
        rom_mode="vanilla",
        render_mode=None,
    ):
        super().__init__()
        self.render_mode = render_mode
        self.crop_dim = tuple(crop_dim)
        self.n_stack, self.n_skip = n_stack, n_skip
        self.width = crop_dim[1] - crop_dim[0]
        self.height = crop_dim[3] - crop_dim[2]
        self.actions = actions
        self._action_bytes = [sum(_BUTTON_MASK[b] for b in combo) for combo in actions]

        self._nes = SuperMarioBrosEnv(rom_mode=rom_mode, target=(world, stage))
        self.action_space = spaces.Discrete(len(actions))
        self.observation_space = spaces.Box(
            low=-1, high=2, shape=(self.height, self.width, n_stack), dtype=np.float32
        )

        self._depth = (n_stack - 1) * n_skip + 1
        self._stack = np.zeros((self.height, self.width, self._depth), dtype=np.float32)
        self._closed = False

    # ---- helpers
    def _frame(self):
        x0, x1, y0, y1 = self.crop_dim
        return smb_grid(self._nes).rendered_screen[y0:y1, x0:x1]

    def _obs(self):
        return self._stack[:, :, :: self.n_skip].copy()

    # ---- gymnasium API
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self._nes.reset()
        self._stack[:] = self._frame()[:, :, None]  # fill history with the first frame
        return self._obs(), {}

    def step(self, action):
        _, reward, done, info = self._nes.step(self._action_bytes[int(action)])
        self._stack[:, :, 1:] = self._stack[:, :, :-1]
        self._stack[:, :, 0] = self._frame()
        return self._obs(), float(reward), bool(done), False, info

    def render(self):
        if self.render_mode == "rgb_array":
            return np.array(self._nes.render(mode="rgb_array"))
        if self.render_mode == "human":
            self._nes.render(mode="human")

    def close(self):
        if not self._closed:
            self._closed = True
            self._nes.close()


def load_smb_env(
    world=1,
    stage=1,
    crop_dim=(0, 16, 0, 13),
    n_stack=4,
    n_skip=4,
    n_envs=1,
    subproc=False,
    render_mode=None,
    seed=None,
):
    """Vectorised, Monitor-wrapped SMB env ready for SB3."""
    cls = SubprocVecEnv if (subproc and n_envs > 1) else DummyVecEnv
    return make_vec_env(
        SMBRamEnv,
        n_envs=n_envs,
        seed=seed,
        vec_env_cls=cls,
        env_kwargs=dict(
            world=world,
            stage=stage,
            crop_dim=crop_dim,
            n_stack=n_stack,
            n_skip=n_skip,
            render_mode=render_mode,
        ),
    )


class SMB:
    """Single-env wrapper holding the processed environment and a trained model."""

    def __init__(self, env, model):
        assert env.num_envs == 1,
        self.env, self.model = env, model

    def _render(self):
        return self.env.env_method("render")[0]

    def play(self, episodes=5, deterministic=False, render=True, return_eval=False):
        """Use load_smb_env(render_mode='human') if render=True."""
        score, info = 0.0, None
        for ep in range(1, episodes + 1):
            obs, done, score = self.env.reset(), False, 0.0
            while not done:
                if render:
                    self._render()
                    time.sleep(0.01)
                action, _ = self.model.predict(obs, deterministic=deterministic)
                obs, reward, dones, infos = self.env.step(action)
                score += float(reward[0])
                done = bool(dones[0])
                info = infos[0]
            print(f"Episode:{ep} Score:{score}")
        return (score, info) if return_eval else None

    def evaluate(self, episodes=20, deterministic=False):
        """returns rewards, steps (both length `episodes`)"""
        return evaluate_policy(
            self.model,
            self.env,
            n_eval_episodes=episodes,
            deterministic=deterministic,
            render=False,
            return_episode_rewards=True,
        )

    def predict_proba(self, state):
        """Action probabilities for a (batched) observation."""
        import torch

        with torch.no_grad():
            obs, _ = self.model.policy.obs_to_tensor(state)
            probs = self.model.policy.get_distribution(obs).distribution.probs
        return probs.cpu().numpy()

    def make_video_frames(self, deterministic=False):
        state, done, score = self.env.reset(), False, 0.0
        while not done:
            probs = self.predict_proba(state)
            action, _ = self.model.predict(state, deterministic=deterministic)
            state, reward, dones, _ = self.env.step(action)
            score += float(reward[0])
            done = bool(dones[0])
            self._make_combined_plot(state, score, probs)

    def _make_combined_plot(self, state, score, prob_actions):
        im_render = self._render()
        n_stack, n_skip = (
            state.shape[-1],
            getattr(self.env.envs[0].unwrapped, "n_skip", 4),
        )
        cmap = colors.ListedColormap(["red", "skyblue", "brown", "blue"])
        norm = colors.BoundaryNorm([-1.5, -0.5, 0.5, 1.5, 2.5], cmap.N)
        action_list = ["+".join(a) for a in SIMPLE_MOVEMENT]

        fig = plt.figure(dpi=100, figsize=(6, 6), tight_layout=True)
        gs = fig.add_gridspec(max(n_stack, 4), 2, width_ratios=[3, 1])
        for n in range(n_stack):
            ax = fig.add_subplot(gs[n, 1])
            ax.imshow(state[0, :, :, n], cmap=cmap, norm=norm)
            ax.set_axis_off()
            ax.text(-0.5, 14.5, "t (current)" if n == 0 else f"t-{n * n_skip}")
        ax = fig.add_subplot(gs[-1, 0])
        ax.bar(action_list, prob_actions[0])
        ax.set_ylim(0, 1.05)
        plt.setp(ax.get_xticklabels(), rotation=45)
        ax = fig.add_subplot(gs[:-1, 0])
        ax.imshow(im_render)
        ax.set_axis_off()
        ax.text(0, -5, f"score: {int(score)}")
        plt.show()
        plt.close(fig)

    def make_animation(
        self,
        deterministic=True,
        filename="gym_animation.gif",
        return_frames=False,
        max_frames=6000,
    ):
        frames, states, done = [], self.env.reset(), False
        while not done and len(frames) < max_frames:
            frames.append(self._render().copy())
            action, _ = self.model.predict(states, deterministic=deterministic)
            states, _, dones, _ = self.env.step(action)
            done = bool(dones[0])
        if return_frames:
            return frames
        imageio.mimsave(filename, frames, fps=50)
