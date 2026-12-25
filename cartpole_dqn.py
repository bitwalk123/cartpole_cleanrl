import random

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim


# 1. Qネットワーク定義（状態から各行動のQ値を出力）
class QNetwork(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(obs_dim, 120),
            nn.ReLU(),
            nn.Linear(120, 84),
            nn.ReLU(),
            nn.Linear(84, act_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)


# 2. シンプルな経験再生バッファ（Replay Buffer）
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


# 3. 探索率（epsilon）の線形スケジュール計算
def linear_schedule(start_e: float, end_e: float, duration: int, t: int) -> float:
    slope = (end_e - start_e) / duration
    return max(slope * t + start_e, end_e)


# 4. 訓練関数
def train(save_path: str = "cartpole_dqn.pt", total_timesteps: int = 150_000):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # ハイパーパラメータ（CleanRLのCartPole設定に準拠）
    learning_rate = 2.5e-4
    buffer_size = 10_000
    gamma = 0.99
    target_network_frequency = 500
    batch_size = 128
    start_e = 1.0
    end_e = 0.05
    exploration_fraction = 0.5
    learning_starts = 10_000
    train_frequency = 10

    env = gym.make("CartPole-v1")
    obs_dim = int(np.array(env.observation_space.shape).prod())
    act_dim = int(env.action_space.n)

    q_network = QNetwork(obs_dim, act_dim).to(device)
    target_network = QNetwork(obs_dim, act_dim).to(device)
    target_network.load_state_dict(q_network.state_dict())
    optimizer = optim.Adam(q_network.parameters(), lr=learning_rate)

    rb = ReplayBuffer(buffer_size, obs_dim, device)

    obs, _ = env.reset(seed=42)
    episode_reward = 0.0
    episode_count = 0

    for global_step in range(total_timesteps):
        # ε-greedy による行動選択
        epsilon = linear_schedule(
            start_e, end_e, int(exploration_fraction * total_timesteps), global_step,
        )
        if random.random() < epsilon:
            action = env.action_space.sample()
        else:
            with torch.no_grad():
                q_values = q_network(
                    torch.tensor(obs, dtype=torch.float32, device=device).unsqueeze(0),
                )
                action = int(torch.argmax(q_values, dim=1).item())

        next_obs, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated
        episode_reward += float(reward)

        # 経験再生バッファへ保存（terminated のみを終端フラグとして扱う）
        rb.add(obs, next_obs, action, float(reward), float(terminated))
        obs = next_obs

        if done:
            episode_count += 1
            if episode_count % 50 == 0:
                print(
                    f"Step: {global_step:6d} | Episode: {episode_count:4d} | "
                    f"Reward: {episode_reward:5.1f} | Epsilon: {epsilon:.2f}",
                )
            obs, _ = env.reset()
            episode_reward = 0.0

        # 学習ステップ
        if global_step > learning_starts and global_step % train_frequency == 0:
            b_obs, b_next_obs, b_actions, b_rewards, b_dones = rb.sample(batch_size)

            with torch.no_grad():
                target_max, _ = target_network(b_next_obs).max(dim=1, keepdim=True)
                td_target = b_rewards + gamma * target_max * (1.0 - b_dones)

            old_val = q_network(b_obs).gather(1, b_actions)
            loss = F.mse_loss(td_target, old_val)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        # ターゲットネットワークの定期同期
        if global_step % target_network_frequency == 0:
            target_network.load_state_dict(q_network.state_dict())

    env.close()
    torch.save(q_network.state_dict(), save_path)
    print(f"\nTraining finished. Model saved to '{save_path}'.")


# 5. 推論（評価）関数
def evaluate(model_path: str = "cartpole_dqn.pt", num_episodes: int = 5):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    env = gym.make("CartPole-v1")
    obs_dim = int(np.array(env.observation_space.shape).prod())
    act_dim = int(env.action_space.n)

    q_network = QNetwork(obs_dim, act_dim).to(device)
    q_network.load_state_dict(
        torch.load(model_path, map_location=device, weights_only=True),
    )
    q_network.eval()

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
                q_values = q_network(obs_tensor)
                action = int(torch.argmax(q_values, dim=1).item())

            obs, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            total_reward += float(reward)

        print(f"Eval Episode {ep}: Reward = {total_reward:.1f}")

    env.close()


if __name__ == "__main__":
    MODEL_FILE = "cartpole_dqn.pt"
    train(save_path=MODEL_FILE, total_timesteps=200_000)
    evaluate(model_path=MODEL_FILE, num_episodes=5)
