import json
import os
import networkx as nx
import numpy as np

class GraphEnvironment:
    def __init__(self, graph_file_path):
        self.graph_file_path = graph_file_path
        self.G = nx.DiGraph()
        self.load_graph()
        self.initial_betweenness = None
        self.prev_modularity = 0.0
        self.prev_cohesion = 0.0
        
        # Hyperparameters for reward function
        self.alpha = 1.0
        self.beta = 1.0
        self.gamma = 1.0
        
    def load_graph(self):
        """Loads the graph from GRAPHIFY graph.json output."""
        if os.path.exists(self.graph_file_path):
            with open(self.graph_file_path, 'r') as f:
                data = json.load(f)
            # Assuming nodes and edges format
            for node in data.get("nodes", []):
                self.G.add_node(node["id"], loc=node.get("loc", 10), complexity=node.get("complexity", 1))
            for edge in data.get("edges", []):
                self.G.add_edge(edge["source"], edge["target"])
        else:
            # Fallback to a dummy graph for testing
            self.G = nx.complete_graph(5, create_using=nx.DiGraph())
            for n in self.G.nodes:
                self.G.nodes[n]['loc'] = 10
                self.G.nodes[n]['complexity'] = 1

    def get_state_representation(self):
        """Returns Adjacency Matrix and Node Features (LOC, Complexity)."""
        adj_matrix = nx.to_numpy_array(self.G)
        node_features = np.array([[self.G.nodes[n].get('loc', 1), 
                                   self.G.nodes[n].get('complexity', 1)] for n in self.G.nodes])
        
        # Degree Centrality (calculated every step, fast)
        deg_centrality = np.array(list(nx.degree_centrality(self.G).values())).reshape(-1, 1)
        node_features = np.hstack([node_features, deg_centrality])
        
        return adj_matrix, node_features

    def calculate_betweenness(self):
        """Heavy operation: only run at start and end."""
        return nx.betweenness_centrality(self.G)

    def step(self, action):
        """
        Executes an action in the Action Space.
        Actions: 
        0: Merge two random nodes
        1: Split a node
        2: Rewire an edge
        """
        # (Mock implementation of structural manipulation)
        if action == 0 and len(self.G.nodes) > 2:
            # Merge
            nodes = list(self.G.nodes)
            u, v = np.random.choice(nodes, 2, replace=False)
            self.G = nx.contracted_nodes(self.G, u, v, self_loops=False)
        elif action == 1 and len(self.G.nodes) > 0:
            # Split (add a dummy node)
            new_node = max(self.G.nodes) + 1 if isinstance(max(self.G.nodes), int) else f"node_{len(self.G.nodes)}"
            self.G.add_node(new_node, loc=5, complexity=1)
            target = np.random.choice(list(self.G.nodes))
            if target != new_node:
                self.G.add_edge(new_node, target)
        elif action == 2 and len(self.G.edges) > 0:
            # Rewire
            edges = list(self.G.edges)
            idx = np.random.choice(len(edges))
            u, v = edges[idx]
            self.G.remove_edge(u, v)
            nodes = list(self.G.nodes)
            new_v = np.random.choice(nodes)
            if u != new_v:
                self.G.add_edge(u, new_v)

        reward = self.calculate_reward(action)
        done = False # Depends on training loop condition
        return self.get_state_representation(), reward, done

    def calculate_reward(self, action):
        """
        Reward Function: alpha * Delta_Modularity + beta * Delta_Cohesion - gamma * Coupling_Penalty - Skills_Logic_Penalty
        """
        try:
            communities = list(nx.community.greedy_modularity_communities(self.G.to_undirected()))
            current_modularity = nx.community.modularity(self.G.to_undirected(), communities)
        except Exception:
            current_modularity = 0.0

        current_cohesion = 0.5 # Mock cohesion
        
        delta_modularity = current_modularity - self.prev_modularity
        delta_cohesion = current_cohesion - self.prev_cohesion
        
        coupling_penalty = 0.2 * nx.density(self.G)
        
        # Penalty for hurting skills logic (mock)
        skills_penalty = 0.0
        if action == 2 and np.random.rand() > 0.8: # Example chance of rewiring hurting logic
            skills_penalty = 0.1
            
        reward = (self.alpha * delta_modularity) + (self.beta * delta_cohesion) - (self.gamma * coupling_penalty) - skills_penalty
        
        self.prev_modularity = current_modularity
        self.prev_cohesion = current_cohesion
        
        return reward

    def reset(self):
        self.load_graph()
        self.initial_betweenness = self.calculate_betweenness()
        
        try:
            communities = list(nx.community.greedy_modularity_communities(self.G.to_undirected()))
            self.prev_modularity = nx.community.modularity(self.G.to_undirected(), communities)
        except Exception:
            self.prev_modularity = 0.0
            
        self.prev_cohesion = 0.5
        
        return self.get_state_representation()

if __name__ == "__main__":
    env = GraphEnvironment("dummy.json")
    state = env.reset()
    print("Initial state features shape:", state[1].shape)
    next_state, reward, done = env.step(action=2)
    print("Reward after step:", reward)
