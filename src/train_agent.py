import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from environment import GraphEnvironment
import os
import matplotlib.pyplot as plt

# PPO hyperparameters
GAMMA = 0.99
GAE_LAMBDA = 0.95 # According to instructions
CLIP_EPSILON = 0.2 # According to instructions
LEARNING_RATE = 3e-4
EPOCHS = 10
MAX_STEPS = 50

class PPOActorCritic(nn.Module):
    def __init__(self, node_feature_dim, action_dim):
        super(PPOActorCritic, self).__init__()
        # Simple MLP for the graph features (Flattened adjacency matrix or summary stats)
        # In a real scenario, a Graph Neural Network (GNN) would be used.
        # Here we just use a summary statistic of the graph features for simplicity.
        self.fc = nn.Sequential(
            nn.Linear(node_feature_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU()
        )
        self.actor = nn.Linear(64, action_dim)
        self.critic = nn.Linear(64, 1)

    def forward(self, state_features):
        x = state_features
        x = self.fc(x)
        action_probs = torch.softmax(self.actor(x), dim=-1)
        value = self.critic(x)
        return action_probs, value

def compute_gae(rewards, values, next_value, gamma, lam):
    gae = 0
    returns = []
    for step in reversed(range(len(rewards))):
        delta = rewards[step] + gamma * next_value - values[step]
        gae = delta + gamma * lam * gae
        returns.insert(0, gae + values[step])
        next_value = values[step]
    return returns

def train_agent():
    # Path to graph.json
    graph_path = os.path.join("..", "PythonClaw", "pythonclaw", "core", "graphify-out", "graph.json")
    env = GraphEnvironment(graph_path)
    
    # Initialize PPO Network
    _, init_features = env.reset()
    feature_dim = init_features.shape[1]
    action_dim = 3 # split, merge, rewire
    model = PPOActorCritic(feature_dim, action_dim)
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    reward_history = []
    
    print("Starting PPO Training with GAE (lambda=0.95) and Clipping (epsilon=0.2)...")

    # Custom Training Loop (No Gymnasium)
    for episode in range(1, 11):
        _, features = env.reset()
        
        states, actions, log_probs, rewards, values = [], [], [], [], []
        
        for step in range(MAX_STEPS):
            features_tensor = torch.FloatTensor(features)
            # Pool features immediately to keep a fixed size vector per state
            pooled_features = features_tensor.mean(dim=0)
            
            # Pass the pooled feature to the model
            action_prob, value = model(pooled_features)
            
            # Sample action
            dist = torch.distributions.Categorical(action_prob)
            action = dist.sample()
            
            # Environment step
            next_state, reward, done = env.step(action.item())
            _, next_features = next_state
            
            states.append(pooled_features)
            actions.append(action)
            log_probs.append(dist.log_prob(action))
            rewards.append(reward)
            values.append(value.squeeze(0))
            
            features = next_features
            if done:
                break
        
        # Calculate returns using GAE
        next_features_tensor = torch.FloatTensor(features)
        pooled_next_features = next_features_tensor.mean(dim=0)
        _, next_value = model(pooled_next_features)
        returns = compute_gae(rewards, [v.item() for v in values], next_value.item(), GAMMA, GAE_LAMBDA)
        returns = torch.FloatTensor(returns)
        values_tensor = torch.stack(values)
        advantages = (returns - values_tensor).detach()
        
        # PPO Update (Clipping)
        old_log_probs = torch.stack(log_probs).detach()
        for _ in range(EPOCHS):
            batch_states = torch.stack(states)
            batch_actions = torch.stack(actions)
            
            curr_action_probs, curr_values = model(batch_states)
            
            # Gather log probs for taken actions
            curr_log_probs = torch.log(curr_action_probs.gather(1, batch_actions.unsqueeze(1)).squeeze(1))
            
            ratio = torch.exp(curr_log_probs - old_log_probs)
            surr1 = ratio * advantages
            surr2 = torch.clamp(ratio, 1.0 - CLIP_EPSILON, 1.0 + CLIP_EPSILON) * advantages
            
            actor_loss = -torch.min(surr1, surr2).mean()
            critic_loss = nn.MSELoss()(curr_values.squeeze(), returns)
            loss = actor_loss + 0.5 * critic_loss
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        episode_reward = sum(rewards)
        reward_history.append(episode_reward)
        print(f"Episode {episode} | Total Reward: {episode_reward:.2f}")

    print("Training Completed.")
    
    # Save results plot
    os.makedirs(os.path.join("..", "results"), exist_ok=True)
    plt.figure()
    plt.plot(reward_history)
    plt.title("Reward over Episodes")
    plt.xlabel("Episode")
    plt.ylabel("Reward")
    plt.savefig(os.path.join("..", "results", "reward_plot.png"))
    print("Saved reward plot to results/reward_plot.png")

if __name__ == "__main__":
    train_agent()
