import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.distributions.categorical import Categorical


# 1. 方策ネットワーク（Actor：各離散行動の選択確率を出力）
class Actor(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, 120),
            nn.ReLU(),
            nn.Linear(120, 84),
            nn.ReLU(),
            nn.Linear(84, act_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

    def get_action(self, x: torch.Tensor):
        logits = self.net(x)
        policy_dist = Categorical(logits=logits)
        action = policy_dist.sample()
        action_probs = policy_dist.probs
        log_prob = F.log_softmax(logits, dim=-1)
        return action, log_prob, action_probs


# 2. ソフトQネットワーク（Critic：状態から全行動のQ値を出力）
class SoftQNetwork(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, 120),
            nn.ReLU(),
            nn.Linear(120, 84),
            nn.ReLU(),
            nn.Linear(84, act_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# 3. 経験再生バッファ（Replay Buffer）
class ReplayBuffer:
    def __init__(self, capacity: int, obs_dim: int, device: torch.device):
        self.capacity = capacity
        self.device = device
        self.ptr = 0
        self.size = 0

        self.obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.next_obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.actions = np.zeros((capacity, 1), dtype=np.int64)
        self.rewards = np.zeros((capacity, 1), dtype=np.float32)
        self.dones = np.zeros((capacity, 1), dtype=np.float32)

    def add(self, obs, next_obs, action, reward, done):
        self.obs[self.ptr] = obs
        self.next_obs[self.ptr] = next_obs
        self.actions[self.ptr] = action
        self.rewards[self.ptr] = reward
        self.dones[self.ptr] = done

        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int):
        idx = np.random.randint(0, self.size, size=batch_size)
        return (
            torch.tensor(self.obs[idx], device=self.device),
            torch.tensor(self.next_obs[idx], device=self.device),
            torch.tensor(self.actions[idx], device=self.device),
            torch.tensor(self.rewards[idx], device=self.device),
            torch.tensor(self.dones[idx], device=self.device),
        )


# 4. 訓練関数
def train(save_path: str = "cartpole_sac.pt", total_timesteps: int = 50_000):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # ハイパーパラメータ（CartPole-v1 向けに調整）
    buffer_size = 10_000
    gamma = 0.99
    tau = 0.05  # ターゲットネットワークのソフト更新係数
    batch_size = 128
    learning_starts = 1_000
    policy_lr = 3e-4
    q_lr = 3e-4
    target_entropy_scale = 0.89

    env = gym.make("CartPole-v1")
    obs_dim = int(np.array(env.observation_space.shape).prod())
    act_dim = int(env.action_space.n)

    actor = Actor(obs_dim, act_dim).to(device)
    qf1 = SoftQNetwork(obs_dim, act_dim).to(device)
    qf2 = SoftQNetwork(obs_dim, act_dim).to(device)
    qf1_target = SoftQNetwork(obs_dim, act_dim).to(device)
    qf2_target = SoftQNetwork(obs_dim, act_dim).to(device)
    qf1_target.load_state_dict(qf1.state_dict())
    qf2_target.load_state_dict(qf2.state_dict())

    q_optimizer = optim.Adam(list(qf1.parameters()) + list(qf2.parameters()), lr=q_lr)
    actor_optimizer = optim.Adam(actor.parameters(), lr=policy_lr)

    # エントロピー温度パラメータ（alpha）の自動調整設定
    target_entropy = -target_entropy_scale * torch.log(
        torch.tensor(1.0 / act_dim, device=device),
    )
    log_alpha = torch.zeros(1, requires_grad=True, device=device)
    alpha = log_alpha.exp().item()
    a_optimizer = optim.Adam([log_alpha], lr=q_lr)

    rb = ReplayBuffer(buffer_size, obs_dim, device)

    obs, _ = env.reset(seed=42)
    episode_reward = 0.0
    episode_count = 0

    for global_step in range(total_timesteps):
        # 初期ステップはランダム探索、以降は方策ネットワークからサンプリング
        if global_step < learning_starts:
            action = env.action_space.sample()
        else:
            with torch.no_grad():
                obs_tensor = torch.tensor(
                    obs,
                    dtype=torch.float32,
                    device=device,
                ).unsqueeze(0)
                action, _, _ = actor.get_action(obs_tensor)
                action = int(action.item())

        next_obs, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated
        episode_reward += float(reward)

        rb.add(obs, next_obs, action, float(reward), float(terminated))
        obs = next_obs

        if done:
            episode_count += 1
            if episode_count % 25 == 0:
                print(
                    f"Step: {global_step:6d} | Episode: {episode_count:4d} | "
                    f"Reward: {episode_reward:5.1f} | Alpha: {alpha:.3f}",
                )
            obs, _ = env.reset()
            episode_reward = 0.0

        # 学習ステップ（サンプル効率が高いため毎ステップ更新）
        if global_step >= learning_starts:
            b_obs, b_next_obs, b_actions, b_rewards, b_dones = rb.sample(batch_size)

            # 1) Critic (Q1, Q2) の更新
            with torch.no_grad():
                _, next_log_pi, next_action_probs = actor.get_action(b_next_obs)
                qf1_next_target = qf1_target(b_next_obs)
                qf2_next_target = qf2_target(b_next_obs)
                min_qf_next_target = next_action_probs * (
                        torch.min(
                            qf1_next_target,
                            qf2_next_target,
                        ) - alpha * next_log_pi
                )
                next_q_value = b_rewards + (
                        1.0 - b_dones) * gamma * min_qf_next_target.sum(
                    dim=1,
                    keepdim=True,
                )

            qf1_a_values = qf1(b_obs).gather(1, b_actions)
            qf2_a_values = qf2(b_obs).gather(1, b_actions)
            qf_loss = F.mse_loss(qf1_a_values, next_q_value) + F.mse_loss(
                qf2_a_values,
                next_q_value,
            )

            q_optimizer.zero_grad()
            qf_loss.backward()
            q_optimizer.step()

            # 2) Actor (Policy) の更新
            _, log_pi, action_probs = actor.get_action(b_obs)
            with torch.no_grad():
                qf1_values = qf1(b_obs)
                qf2_values = qf2(b_obs)
                min_qf_values = torch.min(qf1_values, qf2_values)
            actor_loss = (
                (action_probs * (alpha * log_pi - min_qf_values)).sum(dim=1).mean()
            )

            actor_optimizer.zero_grad()
            actor_loss.backward()
            actor_optimizer.step()

            # 3) エントロピー温度 (alpha) の自動調整
            alpha_loss = (action_probs.detach() * (
                    -log_alpha.exp() * (log_pi + target_entropy).detach())).sum(
                dim=1,
            ).mean()

            a_optimizer.zero_grad()
            alpha_loss.backward()
            a_optimizer.step()
            alpha = log_alpha.exp().item()

            # 4) ターゲットネットワークのソフト更新（Polyak averaging）
            for param, target_param in zip(qf1.parameters(), qf1_target.parameters()):
                target_param.data.copy_(
                    tau * param.data + (1.0 - tau) * target_param.data,
                )

            for param, target_param in zip(qf2.parameters(), qf2_target.parameters()):
                target_param.data.copy_(
                    tau * param.data + (1.0 - tau) * target_param.data,
                )

    env.close()
    torch.save(actor.state_dict(), save_path)
    print(f"\nTraining finished. Model saved to '{save_path}'.")


# 5. 推論（評価）関数
def evaluate(model_path: str = "cartpole_sac.pt", num_episodes: int = 5):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    env = gym.make("CartPole-v1")
    obs_dim = int(np.array(env.observation_space.shape).prod())
    act_dim = int(env.action_space.n)

    actor = Actor(obs_dim, act_dim).to(device)
    actor.load_state_dict(
        torch.load(model_path, map_location=device, weights_only=True),
    )
    actor.eval()

    print("\n--- Evaluation ---")
    for ep in range(1, num_episodes + 1):
        obs, _ = env.reset(seed=100 + ep)
        done = False
        total_reward = 0.0

        while not done:
            with torch.no_grad():
                obs_tensor = torch.tensor(
                    obs,
                    dtype=torch.float32,
                    device=device,
                ).unsqueeze(0)
                logits = actor(obs_tensor)
                action = int(torch.argmax(logits, dim=1).item())

            obs, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            total_reward += float(reward)

        print(f"Eval Episode {ep}: Reward = {total_reward:.1f}")

    env.close()


if __name__ == "__main__":
    MODEL_FILE = "cartpole_sac.pt"
    train(save_path=MODEL_FILE, total_timesteps=200_000)
    evaluate(model_path=MODEL_FILE, num_episodes=5)
