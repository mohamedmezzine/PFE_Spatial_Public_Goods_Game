"""
Enhanced memory management with prioritized experience replay for better learning.
"""

import numpy as np
from collections import deque
import heapq
import pickle


class SumTree:
    """
    Binary tree data structure for efficient prioritized sampling.
    Stores priorities in leaf nodes and sums in internal nodes.
    """

    def __init__(self, capacity):
        self.capacity = capacity
        self.tree = np.zeros(2 * capacity - 1)
        self.data = np.zeros(capacity, dtype=object)
        self.data_pointer = 0
        self.n_entries = 0

    def _propagate(self, idx, change):
        """Propagate priority change up the tree."""
        parent = (idx - 1) // 2
        self.tree[parent] += change
        if parent != 0:
            self._propagate(parent, change)

    def _retrieve(self, idx, s):
        """Retrieve sample index based on priority sum."""
        left = 2 * idx + 1
        right = left + 1

        if left >= len(self.tree):
            return idx

        if s <= self.tree[left]:
            return self._retrieve(left, s)
        else:
            return self._retrieve(right, s - self.tree[left])

    def total(self):
        """Get total priority sum."""
        return self.tree[0]

    def add(self, priority, data):
        """Add new experience with priority."""
        idx = self.data_pointer + self.capacity - 1

        self.data[self.data_pointer] = data
        self.update(idx, priority)

        self.data_pointer = (self.data_pointer + 1) % self.capacity
        self.n_entries = min(self.n_entries + 1, self.capacity)

    def update(self, idx, priority):
        """Update priority of existing experience."""
        change = priority - self.tree[idx]
        self.tree[idx] = priority
        self._propagate(idx, change)

    def get(self, s):
        """Get experience based on priority sum."""
        idx = self._retrieve(0, s)
        data_idx = idx - self.capacity + 1
        return idx, self.tree[idx], self.data[data_idx]


class PrioritizedExperienceMemory:
    """
    Prioritized experience replay memory for more efficient learning.
    Samples important transitions more frequently.
    """

    def __init__(self, capacity, alpha=0.6, beta_start=0.4, beta_frames=100000):
        """
        Initialize prioritized memory.

        Args:
            capacity: Maximum number of experiences
            alpha: How much prioritization to use (0 = uniform, 1 = full prioritization)
            beta_start: Initial importance sampling weight
            beta_frames: Frames over which to anneal beta to 1
        """
        self.tree = SumTree(capacity)
        self.capacity = capacity
        self.alpha = alpha
        self.beta_start = beta_start
        self.beta_frames = beta_frames
        self.frame = 1
        self.epsilon = 1e-6  # Small constant to ensure non-zero priorities

    def _get_priority(self, error):
        """Calculate priority from TD error."""
        return (np.abs(error) + self.epsilon) ** self.alpha

    def add_experience(self, state, action, reward, next_state, priority=None):
        """Add experience with priority (defaults to max priority)."""
        if priority is None:
            priority = self.tree.tree[self.tree.capacity - 1:].max()
            if priority == 0:
                priority = 1.0

        experience = (state, action, reward, next_state)
        self.tree.add(priority, experience)

    def sample(self, batch_size):
        """
        Sample batch of experiences with importance sampling weights.

        Returns:
            batch: Tuple of (states, actions, rewards, next_states)
            indices: Indices of sampled experiences
            weights: Importance sampling weights
        """
        if self.tree.n_entries < batch_size:
            return None, None, None

        batch = []
        indices = []
        weights = []
        segment = self.tree.total() / batch_size

        # Calculate current beta
        beta = min(1.0, self.beta_start + (1.0 - self.beta_start) * self.frame / self.beta_frames)
        self.frame += 1

        # Calculate max weight for normalization
        min_prob = self.tree.tree[self.tree.capacity - 1:].min() / self.tree.total()
        max_weight = (self.tree.n_entries * min_prob) ** (-beta)

        for i in range(batch_size):
            a = segment * i
            b = segment * (i + 1)

            s = np.random.uniform(a, b)
            idx, priority, data = self.tree.get(s)

            # Calculate importance sampling weight
            prob = priority / self.tree.total()
            weight = (self.tree.n_entries * prob) ** (-beta)
            weights.append(weight / max_weight)

            indices.append(idx)
            batch.append(data)

        # Unpack batch
        states = np.array([e[0] for e in batch])
        actions = np.array([e[1] for e in batch])
        rewards = np.array([e[2] for e in batch])
        next_states = np.array([e[3] for e in batch])

        return (states, actions, rewards, next_states), indices, weights

    def update_priorities(self, indices, errors):
        """Update priorities based on TD errors."""
        for idx, error in zip(indices, errors):
            priority = self._get_priority(error)
            self.tree.update(idx, priority)

    def __len__(self):
        """Return current size of memory."""
        return self.tree.n_entries

    def save_to_file(self, filename):
        """Save memory to file."""
        data = {
            'tree': self.tree.tree,
            'data': self.tree.data,
            'data_pointer': self.tree.data_pointer,
            'n_entries': self.tree.n_entries,
            'frame': self.frame
        }
        with open(filename, 'wb') as f:
            pickle.dump(data, f)

    def load_from_file(self, filename):
        """Load memory from file."""
        with open(filename, 'rb') as f:
            data = pickle.load(f)

        self.tree.tree = data['tree']
        self.tree.data = data['data']
        self.tree.data_pointer = data['data_pointer']
        self.tree.n_entries = data['n_entries']
        self.frame = data['frame']


class ExperienceMemory:
    """
    Standard experience replay memory (kept for compatibility).
    """

    def __init__(self, capacity):
        """
        Initialize an experience memory with a fixed capacity.

        Args:
            capacity (int): Maximum number of experiences to store.
        """
        self.memory = deque(maxlen=capacity)
        self.priorities = deque(maxlen=capacity)

    def add_experience(self, state, action, reward, next_state, priority=1.0):
        """
        Add an experience to memory.

        Args:
            state: Current state
            action: Action taken
            reward: Reward received
            next_state: Next state
            priority: Priority for sampling (not used in basic replay)
        """
        self.memory.append((state, action, reward, next_state))
        self.priorities.append(priority)

    def get_batch(self, batch_size):
        """
        Get a random batch of experiences from memory.

        Args:
            batch_size (int): Size of the batch to return.

        Returns:
            Tuple of (states, actions, rewards, next_states) or None if not enough experiences.
        """
        if len(self.memory) < batch_size:
            return None

        indices = np.random.choice(len(self.memory), batch_size, replace=False)
        batch = [self.memory[i] for i in indices]

        states = np.array([x[0] for x in batch])
        actions = np.array([x[1] for x in batch])
        rewards = np.array([x[2] for x in batch])
        next_states = np.array([x[3] for x in batch])

        return states, actions, rewards, next_states

    def sample(self, batch_size):
        """
        Sample with uniform weights (for compatibility with prioritized replay).

        Returns:
            batch: Tuple of (states, actions, rewards, next_states)
            indices: Indices of sampled experiences
            weights: Uniform weights
        """
        batch = self.get_batch(batch_size)
        if batch is None:
            return None, None, None

        # Return uniform weights
        indices = list(range(batch_size))
        weights = np.ones(batch_size)

        return batch, indices, weights

    def update_priorities(self, indices, errors):
        """Update priorities (no-op for standard replay)."""
        pass

    def __len__(self):
        """Return the current size of the memory."""
        return len(self.memory)

    def save_to_file(self, filename):
        """
        Save experiences to a file.

        Args:
            filename (str): File to save experiences to.
        """
        data = {
            'memory': list(self.memory),
            'priorities': list(self.priorities)
        }
        with open(filename, 'wb') as f:
            pickle.dump(data, f)

    def load_from_file(self, filename):
        """
        Load experiences from a file.

        Args:
            filename (str): File to load experiences from.
        """
        with open(filename, 'rb') as f:
            data = pickle.load(f)

        self.memory = deque(data['memory'], maxlen=self.memory.maxlen)
        self.priorities = deque(data.get('priorities', [1.0] * len(data['memory'])),
                              maxlen=self.priorities.maxlen)