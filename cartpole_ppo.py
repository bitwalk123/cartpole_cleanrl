import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions.categorical import Categorical


# 1. ネットワーク定義（将来、辞書型観測などへ拡張する際はここを編集します）
class Agent(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int):
        super().__init__()
        # 価値関数（Critic）
        self.critic = nn.Sequential(
            nn.Linear(obs_dim, 64),
            nn.Tanh(),
            nn.Linear(64, 64),
            nn.Tanh(),
            nn.Linear(64, 1),
        )
        # 方策関数（Actor）
        self.actor = nn.Sequential(
            nn.Linear(obs_dim, 64),
            nn.Tanh(),
            nn.Linear(64, 64),
            nn.Tanh(),
            nn.Linear(64, act_dim),
        )

    def get_value(self, x: torch.Tensor) -> torch.Tensor:
        return self.critic(x)

    def get_action_and_value(self, x: torch.Tensor, action: torch.Tensor | None = None):
        logits = self.actor(x)
        probs = Categorical(logits=logits)
        if action is None:
            action = probs.sample()
        return action, probs.log_prob(action), probs.entropy(), self.critic(x)


# 2. 訓練関数
def train(save_path: str = "cartpole_ppo.pt", total_timesteps: int = 50_000):
    # GPUが利用可能になれば自動的にCUDAを使用します
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # 並列環境（CPU負荷を抑えるため4並列に設定。GPU移行時は16〜64等に増やせます）
    num_envs = 4
    num_steps = 128
    batch_size = num_envs * num_steps
    minibatch_size = 64
    update_epochs = 4
    gamma = 0.99
    gae_lambda = 0.95
    clip_coef = 0.2
    ent_coef = 0.01
    vf_coef = 0.5
    learning_rate = 2.5e-4

    envs = gym.vector.SyncVectorEnv(
        [lambda: gym.make("CartPole-v1") for _ in range(num_envs)],
    )
    obs_dim = int(np.array(envs.single_observation_space.shape).prod())
    act_dim = int(envs.single_action_space.n)

    agent = Agent(obs_dim, act_dim).to(device)
    optimizer = optim.Adam(agent.parameters(), lr=learning_rate, eps=1e-5)

    # ロールアウト用バッファ
    obs = torch.zeros((num_steps, num_envs, obs_dim), device=device)
    actions = torch.zeros((num_steps, num_envs), device=device)
    logprobs = torch.zeros((num_steps, num_envs), device=device)
    rewards = torch.zeros((num_steps, num_envs), device=device)
    dones = torch.zeros((num_steps, num_envs), device=device)
    values = torch.zeros((num_steps, num_envs), device=device)

    global_step = 0
    next_obs, _ = envs.reset(seed=42)
    next_obs = torch.tensor(next_obs, dtype=torch.float32, device=device)
    next_done = torch.zeros(num_envs, device=device)

    num_updates = total_timesteps // batch_size
    episode_rewards = np.zeros(num_envs)

    for update in range(1, num_updates + 1):
        # データ収集（ロールアウト）
        for step in range(num_steps):
            global_step += num_envs
            obs[step] = next_obs
            dones[step] = next_done

            with torch.no_grad():
                action, logprob, _, value = agent.get_action_and_value(next_obs)
                values[step] = value.flatten()
            actions[step] = action
            logprobs[step] = logprob

            next_obs_np, reward, terminations, truncations, _ = envs.step(
                action.cpu().numpy(),
            )
            done = np.logical_or(terminations, truncations)
            rewards[step] = torch.tensor(reward, dtype=torch.float32, device=device)
            next_obs = torch.tensor(next_obs_np, dtype=torch.float32, device=device)
            next_done = torch.tensor(done, dtype=torch.float32, device=device)

            # コンソール表示用の累積報酬トラッキング
            episode_rewards += reward
            for i, d in enumerate(done):
                if d:
                    if global_step % 4000 < num_envs * 10:  # ログ過多を防ぐ簡易間引き
                        print(
                            f"Step: {global_step:6d} | Episode Reward: "
                            f"{episode_rewards[i]:.1f}",
                        )
                    episode_rewards[i] = 0.0

        # GAE（Generalized Advantage Estimation）によるアドバンテージ計算
        with torch.no_grad():
            next_value = agent.get_value(next_obs).reshape(1, -1)
            advantages = torch.zeros_like(rewards, device=device)
            lastgaelam = 0
            for t in reversed(range(num_steps)):
                if t == num_steps - 1:
                    nextnonterminal = 1.0 - next_done
                    nextvalues = next_value
                else:
                    nextnonterminal = 1.0 - dones[t + 1]
                    nextvalues = values[t + 1]
                delta = rewards[t] + gamma * nextvalues * nextnonterminal - values[t]
                advantages[t] = lastgaelam = (
                    delta + gamma * gae_lambda * nextnonterminal * lastgaelam
                )
            returns = advantages + values

        # バッチの平坦化とPPOによるネットワーク更新
        b_obs = obs.reshape((-1, obs_dim))
        b_logprobs = logprobs.reshape(-1)
        b_actions = actions.reshape(-1)
        b_advantages = advantages.reshape(-1)
        b_returns = returns.reshape(-1)

        b_inds = np.arange(batch_size)
        for _ in range(update_epochs):
            np.random.shuffle(b_inds)
            for start in range(0, batch_size, minibatch_size):
                end = start + minibatch_size
                mb_inds = b_inds[start:end]

                _, newlogprob, entropy, newvalue = agent.get_action_and_value(
                    b_obs[mb_inds], b_actions.long()[mb_inds],
                )
                logratio = newlogprob - b_logprobs[mb_inds]
                ratio = logratio.exp()

                mb_advantages = b_advantages[mb_inds]
                mb_advantages = (mb_advantages - mb_advantages.mean()) / (
                            mb_advantages.std() + 1e-8)

                # Policy Loss
                pg_loss1 = -mb_advantages * ratio
                pg_loss2 = -mb_advantages * torch.clamp(
                    ratio,
                    1 - clip_coef,
                    1 + clip_coef,
                )
                pg_loss = torch.max(pg_loss1, pg_loss2).mean()

                # Value Loss
                newvalue = newvalue.view(-1)
                v_loss = 0.5 * ((newvalue - b_returns[mb_inds]) ** 2).mean()

                entropy_loss = entropy.mean()
                loss = pg_loss - ent_coef * entropy_loss + v_loss * vf_coef

                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(agent.parameters(), 0.5)
                optimizer.step()

    envs.close()
    # モデルの重みのみを保存（非常に軽量）
    torch.save(agent.state_dict(), save_path)
    print(f"\nTraining finished. Model saved to '{save_path}'.")


# 3. 推論（評価）関数
def evaluate(model_path: str = "cartpole_ppo.pt", num_episodes: int = 5):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    env = gym.make("CartPole-v1")
    obs_dim = int(np.array(env.observation_space.shape).prod())
    act_dim = int(env.action_space.n)

    agent = Agent(obs_dim, act_dim).to(device)
    agent.load_state_dict(
        torch.load(model_path, map_location=device, weights_only=True),
    )
    agent.eval()  # 推論モードに切り替え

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
                # 推論時は確率的サンプリングではなく、最も確率の高い行動（argmax）を選択
                logits = agent.actor(obs_tensor)
                action = torch.argmax(logits, dim=1).item()

            obs, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            total_reward += float(reward)

        print(f"Eval Episode {ep}: Reward = {total_reward:.1f}")

    env.close()


if __name__ == "__main__":
    MODEL_FILE = "cartpole_ppo.pt"
    train(save_path=MODEL_FILE, total_timesteps=200_000)
    evaluate(model_path=MODEL_FILE, num_episodes=5)
